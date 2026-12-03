"""Build the editable academic report and slides from the active AgroVision experiment."""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.config import ARTIFACTS, MODEL_NAMES
from backend.app.services.artifacts import (
    BASELINE_ID, active_bundle, cpu_benchmark_path, model_display_name,
    model_metadata, optional_json, original_cnn_metrics, read_json,
)

DOCS = ROOT / "docs"
OUTPUT = ROOT / "deliverables"
MEDIA = ROOT / ".cache" / "academic"
SHOTS = DOCS / "screenshots"
STUDENT = read_json(ROOT / "data" / "student_info.json")
TITLE = STUDENT["academic_title"]
DIAGRAMS = {
    "architecture": ("Training notebook", "Verified artifact import", "FastAPI on Windows", "React browser UI"),
    "training": ("Original color images", "Validate and group", "Stratified split", "Fit and evaluate"),
    "inference": ("Upload and validate", "RGB decode and resize", "Keras CPU forward", "Rank and label"),
    "dataflow": ("Frozen manifest", "Model and metrics ZIP", "Active snapshot", "Prediction and analytics"),
    "comparison": ("Identical held-out split", "Test predictions", "Accuracy and macro F1", "Size and CPU timing"),
}
CAPTIONS = {
    "architecture": "System components from notebook to browser.",
    "training": "Image preparation and training stages.",
    "inference": "Local CPU inference path.",
    "dataflow": "Artifact data flow from experiment to application.",
    "comparison": "Controlled comparison uses the same held-out images.",
    "dashboard": "Application overview captured from the running local application.",
    "detection": "Leaf detection captured from the running local application.",
    "distribution": "Selected training, validation and test images grouped by crop.",
    "curves": "Training and validation curves from each model’s epoch journal.",
    "cnn_confusion": "Original and optimized CNN confusion matrices on the same held-out images and color scale.",
}


def experiment():
    run = active_bundle(ARTIFACTS)
    dataset = optional_json(run / "dataset" / "dataset_metadata.json")
    models = {}
    if dataset:
        for model_id in MODEL_NAMES:
            spec = model_metadata(run, model_id)
            if not spec:
                continue
            folder = run / "models" / model_id
            models[model_id] = {
                **read_json(folder / "metrics.json"),
                "name": model_display_name(model_id, spec[0]),
                "metadata": spec[0],
                "history": read_json(folder / "history.json"),
                "cpu": optional_json(cpu_benchmark_path(ARTIFACTS, spec[0])),
            }
        if "custom_cnn" in models:
            original = original_cnn_metrics(run, models["custom_cnn"]["metadata"])
            if original:
                models[BASELINE_ID] = {
                    **original["metrics"], "metadata": original["metadata"], "name": original["name"],
                    "history": original["history"], "cpu": original["cpu_benchmark"], "research_only": True,
                    "matrix": original["confusion_matrix"]["matrix"],
                }
                models["custom_cnn"]["matrix"] = read_json(run / "models/custom_cnn/confusion_matrix.json")["matrix"]
    verification = optional_json(ROOT / ".cache" / "demo-verification.json", {})
    return dataset, models, verification


def pct(value):
    return f"{100 * value:.2f}%"


def results_table(models):
    rows = [["Architecture", "Accuracy", "Macro F1", "Size", "CPU median"]]
    entries = list(MODEL_NAMES.items())
    if BASELINE_ID in models:
        entries.append((BASELINE_ID, "Original Custom CNN"))
    for model_id, name in entries:
        model = models.get(model_id)
        if model:
            rows.append([model["name"], pct(model["accuracy"]), pct(model["macro_f1"]),
                         f"{model['model_size_mb']:.2f} MB",
                         f"{model['cpu']['median_ms']:.2f} ms" if model["cpu"] else "Pending"])
        else:
            rows.append([name, "Pending", "Pending", "Pending", "Pending"])
    return rows


def run_summary(dataset, models):
    if not dataset or not models:
        return "A completed MobileNetV2 evaluation has yet to be imported."
    model_id = max((key for key in models if key in MODEL_NAMES), key=lambda key: models[key]["macro_f1"])
    model = models[model_id]
    lead = " led with" if len(models) > 1 else " achieved"
    return (f"{model['name']}{lead} {pct(model['accuracy'])} accuracy and {pct(model['macro_f1'])} macro F1 "
            f"on {model['test_samples']:,} held-out images from the {dataset['mode']} experiment.")


def latency_summary(models):
    timed = {key: row["cpu"] for key, row in models.items() if row["cpu"] and key in MODEL_NAMES}
    if not timed:
        return "Local CPU timings are pending."
    fastest = min(timed, key=lambda key: timed[key]["median_ms"])
    return (f"{models[fastest]['name']} recorded the lowest local CPU median among active models "
            f"({timed[fastest]['median_ms']:.2f} ms), including image preprocessing.")


def result_paragraphs(dataset, models):
    text = [run_summary(dataset, models)]
    if not dataset or not models:
        return text
    split = dataset["split_counts"]
    text.append(f"Experiment {dataset['experiment_id']} selected {dataset['selected_images']:,} images. "
                f"The split contains {split['train']:,} training, {split['validation']:,} validation and "
                f"{split['test']:,} test examples. {dataset['selected_images_with_source_leaf_id']:,} selected images "
                f"matched an official leaf identifier. Validation rejected {dataset['invalid_images']:,} invalid files, "
                f"{dataset['exact_duplicates_removed']:,} duplicates and {dataset['conflicting_group_images_removed']:,} conflicting group members.")
    for model in models.values():
        if model.get("research_only"):
            continue
        runtime = model["metadata"]["runtime"]
        cpu = model["cpu"]
        text.append(f"{model['name']} recorded macro precision {pct(model['macro_precision'])}, macro recall "
                    f"{pct(model['macro_recall'])}, and weighted F1 {pct(model['weighted_f1'])}. The model has "
                    f"{model['parameters']:,} parameters and selected epoch {model['metadata']['best_epoch']}. "
                    f"Completed fitting epochs took {model['training_seconds'] / 60:.2f} minutes using "
                    f"TensorFlow {runtime['tensorflow']} and Keras {runtime['keras']} on {runtime['device']} "
                    f"({runtime['precision']})."
                    + (f" Local CPU p95 was {cpu['p95_ms']:.2f} ms." if cpu else ""))
    if len(models) > 1:
        text.append(latency_summary(models) + " The held-out split was identical. Training hardware and precision differed between phases.")
    return text


def cnn_study(models):
    if BASELINE_ID not in models:
        return ["Optimized CNN evaluation is pending."]
    original, optimized = models[BASELINE_ID], models["custom_cnn"]
    original_best = original["history"][original["metadata"]["best_epoch"] - 1]
    selection = optimized["metadata"]["validation_selection"]
    extended = next(row for row in selection["candidates"] if row["variant"] == "extended_baseline")
    winner = selection["winner"]
    gain = 100 * (optimized["accuracy"] - original["accuracy"])
    return [
        f"The original 98,822-parameter CNN stopped after five epochs. Its epoch-three checkpoint recorded "
        f"{pct(original_best['val_accuracy'])} validation accuracy and {original_best['val_loss']:.3f} validation loss. "
        f"The extended three-block candidate reached {pct(extended['accuracy'])} validation accuracy and "
        f"{pct(extended['macro_f1'])} macro F1. The longer schedule also changed stopping and learning-rate patience.",
        f"The scratch-trained four-block CNN won on validation with {pct(winner['accuracy'])} accuracy, "
        f"{pct(winner['macro_f1'])} macro F1 and {winner['val_loss']:.3f} loss at epoch {winner['epoch']}. "
        f"Only that winner was evaluated in Phase 3 on the original {optimized['test_samples']:,} held-out images. "
        f"Accuracy reached {pct(optimized['accuracy'])}, up {gain:.2f} percentage points from the original "
        f"{pct(original['accuracy'])}. Macro F1 rose from {pct(original['macro_f1'])} to {pct(optimized['macro_f1'])}. "
        "Architecture and scheduling both changed, so this experiment cannot isolate their effects.",
    ]


def evidence_paragraph(verification, dataset):
    prediction = verification.get("model_prediction")
    if not prediction or not dataset or verification.get("experiment_id") != dataset["experiment_id"]:
        return "A browser prediction capture remains pending until the active experiment is verified."
    actual = prediction["expected"].replace("___", " / ").replace("_", " ")
    result = prediction["prediction"]
    return (f"The browser smoke test used a held-out {actual} image. The API returned "
            f"{result['species']} / {result['disease']} with {pct(result['confidence'])} confidence and a "
            f"{prediction['inference_ms']:.2f} ms forward pass. The browser blocked external requests during verification.")


def font(size, bold=False):
    windows = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(windows), size) if windows.exists() else ImageFont.load_default()


def make_figures(models, dataset_bundle=None):
    paths = {}
    for name, labels in DIAGRAMS.items():
        image = Image.new("RGB", (1420, 180), "#f5f9f6")
        draw = ImageDraw.Draw(image)
        for index, label in enumerate(labels):
            start = 28 + index * 354
            draw.rounded_rectangle((start, 48, start + 290, 129), 12, fill="#e1f2e8", outline="#569571", width=2)
            draw.text((start + 145, 88), label, font=font(21, True), fill="#193328", anchor="mm")
            if index < 3:
                draw.line((start + 296, 88, start + 341, 88), fill="#28754e", width=4)
                draw.polygon([(start + 342, 88), (start + 330, 81), (start + 330, 95)], fill="#28754e")
        path = MEDIA / f"{name}.png"
        image.save(path)
        paths[name] = path
    for shot in ("dashboard", "detection"):
        path = SHOTS / f"{shot}.png"
        if path.is_file():
            paths[shot] = path
    mobile = models.get("mobilenetv2")
    if not mobile:
        return paths
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    distribution = read_json((dataset_bundle or active_bundle(ARTIFACTS)) / "dataset" / "class_distribution.json")
    crop_splits = {}
    for row in distribution:
        crop = row["class_id"].split("___", 1)[0].rstrip(",").replace("_", " ")
        counts = crop_splits.setdefault(crop, [0, 0, 0])
        for index, split in enumerate(("train", "validation", "test")):
            counts[index] += row[split]
    crops = list(crop_splits)
    fig, axis = plt.subplots(figsize=(8.5, 3.45), layout="constrained")
    left = [0] * len(crops)
    for index, (label, color) in enumerate((("Training", "#17794f"), ("Validation", "#6992aa"), ("Test", "#c48d40"))):
        counts = [crop_splits[crop][index] for crop in crops]
        axis.barh(crops, counts, color=color, left=left, label=label)
        left = [previous + current for previous, current in zip(left, counts)]
    axis.invert_yaxis()
    axis.set_xlabel("Selected images")
    axis.legend(frameon=False, fontsize=8)
    axis.tick_params(axis="y", labelsize=8)
    paths["distribution"] = MEDIA / "distribution.png"
    fig.savefig(paths["distribution"], dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(len(models), 2, figsize=(8.5, 2.25 * len(models)), layout="constrained", squeeze=False)
    for model_id, pair in zip(models, axes):
        history = models[model_id]["history"]
        for axis, metric in zip(pair, ("accuracy", "loss")):
            for key, color, label in ((metric, "#087d50", "Training"), (f"val_{metric}", "#4f669e", "Validation")):
                axis.plot([row["epoch"] for row in history], [row[key] for row in history],
                          color=color, label=label, linewidth=2, marker="o", markersize=3)
            fine_start = next((row["epoch"] for row in history if row.get("stage") == "fine"), None)
            if fine_start:
                axis.axvline(fine_start - 0.5, color="#a6742f", linestyle="--", linewidth=1.35)
            axis.set(title=f"{models[model_id]['name']} {metric}", xlabel="Epoch")
            axis.grid(axis="y", alpha=0.25)
            axis.legend(frameon=False, fontsize=8)
    paths["curves"] = MEDIA / "learning_curves.png"
    fig.savefig(paths["curves"], dpi=170)
    plt.close(fig)
    if BASELINE_ID in models:
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), layout="constrained")
        order = (BASELINE_ID, "custom_cnn")
        maximum = max(max(map(max, models[key]["matrix"])) for key in order)
        for axis, key in zip(axes, order):
            heatmap = axis.imshow(models[key]["matrix"], cmap="Greens", vmin=0, vmax=maximum)
            axis.set(title=models[key]["name"], xlabel="Predicted class index", ylabel="True class index")
        fig.colorbar(heatmap, ax=axes, label="Images", shrink=0.85)
        paths["cnn_confusion"] = MEDIA / "cnn_confusion.png"
        fig.savefig(paths["cnn_confusion"], dpi=170)
        plt.close(fig)
    return paths


def report_sections():
    source = (DOCS / "PROJECT_REPORT.md").read_text(encoding="utf-8")
    records = re.split(r"^## ", source, flags=re.MULTILINE)[1:]
    return [(record.splitlines()[0], "\n".join(record.splitlines()[1:]).strip()) for record in records]


def styled_doc():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.left_margin, section.right_margin = Inches(0.92), Inches(0.92)
    section.top_margin, section.bottom_margin = Inches(0.85), Inches(0.78)
    section.header_distance, section.footer_distance = Inches(0.43), Inches(0.42)
    section.different_first_page_header_footer = True
    for name, size in (("Normal", 11.5), ("Title", 32), ("Heading 1", 24), ("Heading 2", 13), ("Caption", 9)):
        style = doc.styles[name]
        style.font.name, style.font.size = "Calibri", Pt(size)
        style.font.color.rgb = RGBColor.from_string("000000")
        style.paragraph_format.space_after = Pt(9)
        style.paragraph_format.line_spacing = 1.22
    doc.styles["Normal"].paragraph_format.widow_control = True
    for name in ("Title", "Subtitle"):
        properties = doc.styles[name]._element.get_or_add_pPr()
        border = properties.find(qn("w:pBdr"))
        if border is not None:
            properties.remove(border)
    apply_report_identity(doc)
    return doc


def apply_report_identity(doc):
    doc.core_properties.title = TITLE
    doc.core_properties.subject = f"{STUDENT['course']} {STUDENT['project_type']} Report, {STUDENT['academic_session']}"
    doc.core_properties.author = STUDENT["name"]
    section = doc.sections[0]
    header = section.header.paragraphs[0]
    header.clear()
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.add_run(f"{STUDENT['project_name'].upper()}   /   {STUDENT['course'].upper()} {STUDENT['project_type'].upper()}").font.size = Pt(8)
    footer = section.footer.paragraphs[0]
    footer.clear()
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run(f"{STUDENT['name']}   /   {STUDENT['roll_number']}   /   {STUDENT['academic_session']}   /   ").font.size = Pt(8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def word_table(doc, rows):
    table = doc.add_table(rows=0, cols=len(rows[0]))
    table.style = "Table Grid"
    props = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement(f"w:{edge}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "5")
        border.set(qn("w:color"), "D9D9D9")
        borders.append(border)
    props.append(borders)
    for index, row in enumerate(rows):
        cells = table.add_row().cells
        for cell, text in zip(cells, row):
            para = cell.paragraphs[0]
            para.paragraph_format.space_before = Pt(4)
            para.paragraph_format.space_after = Pt(4)
            run = para.add_run(text)
            run.font.size = Pt(9.2)
            if index == 0:
                run.bold = True
                shade = OxmlElement("w:shd")
                shade.set(qn("w:fill"), "E5EBE8")
                cell._tc.get_or_add_tcPr().append(shade)
        if index == 0:
            cells[0]._tc.getparent().get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_cover(doc):
    for label in (STUDENT["university"], f"Department of {STUDENT['department']}"):
        doc.add_paragraph(label).alignment = WD_ALIGN_PARAGRAPH.CENTER
    title = doc.add_heading(TITLE, 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(92)
    for label in (STUDENT["project_name"], f"{STUDENT['course']} {STUDENT['project_type']} Report",
                  f"Submitted by {STUDENT['name']}", f"Roll No. {STUDENT['roll_number']}",
                  f"{STUDENT['course']} — {STUDENT['year']}",
                  f"{STUDENT['semester']} | Section {STUDENT['section']}",
                  f"Under the guidance of {STUDENT['guide']}",
                  f"Academic Session {STUDENT['academic_session']}"):
        paragraph = doc.add_paragraph(label)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    doc.add_heading("Certificate", 1)
    doc.add_paragraph(
        f"Submitted for departmental review by {STUDENT['name']} ({STUDENT['roll_number']}) "
        f"of the Department of {STUDENT['department']}, {STUDENT['university']}, in academic session "
        f"{STUDENT['academic_session']}. This page is reserved for departmental certification after review "
        f"of the minor project titled {TITLE}."
    )
    doc.add_paragraph(f"Project guide  {STUDENT['guide']}")
    doc.add_paragraph("Project guide signature ____________________     Date ____________")
    doc.add_paragraph("Department representative ____________________     Date ____________")
    doc.add_page_break()
    doc.add_heading("Declaration", 1)
    doc.add_paragraph(
        f"I, {STUDENT['name']} (Roll No. {STUDENT['roll_number']}), submit this report in partial fulfillment of the "
        f"{STUDENT['course']} minor project requirement at {STUDENT['university']} for academic session "
        f"{STUDENT['academic_session']}. "
        "Datasets, published methods and software resources used in the work are acknowledged. "
        "The experiment measurements are tied to the artifacts identified in the report."
    )
    doc.add_paragraph("Student signature ____________________     Date ____________")
    doc.add_page_break()
    doc.add_heading("Acknowledgement", 1)
    doc.add_paragraph(
        f"I acknowledge the guidance of {STUDENT['guide']} and the support of the Department of "
        f"{STUDENT['department']} at {STUDENT['university']}. "
        "I also acknowledge the contributors who released the PlantVillage images, grouping metadata, "
        "and open-source tools used for this project."
    )
    doc.add_heading("Student Information", 2)
    word_table(doc, [["Field", "Details"]] + [
        [label, STUDENT[key]] for label, key in (
            ("Name", "name"), ("Roll Number", "roll_number"), ("College", "college"),
            ("University", "university"), ("Department", "department"), ("Course", "course"),
            ("Year", "year"), ("Semester", "semester"), ("Section", "section"),
            ("Academic Session", "academic_session"), ("Project Guide", "guide"),
        )
    ])


def build_report(dataset, models, verification, figures):
    doc = styled_doc()
    add_cover(doc)
    figure_number = table_number = 0
    sections = report_sections()
    for index, (title, body) in enumerate(sections):
        doc.add_page_break()
        doc.add_heading(title, 1)
        result = run_summary(dataset, models)
        conclusion = result
        if len(models) == 1:
            conclusion += " Custom CNN and ResNet50 results are pending. An accuracy-efficiency ranking requires shared-split measurements for additional models."
        elif models:
            conclusion += " " + latency_summary(models)
        for block in re.split(r"\n\n+", body):
            if block.startswith("|"):
                rows = [[cell.strip() for cell in line.strip("|").split("|")]
                        for line in block.splitlines() if not line.startswith("| ---")]
                table_number += 1
                doc.add_paragraph(f"Table {table_number}. {title}.", "Caption")
                word_table(doc, rows)
            elif block == "{{RESULTS}}":
                for text in result_paragraphs(dataset, models):
                    doc.add_paragraph(text)
                table_number += 1
                doc.add_paragraph(f"Table {table_number}. Held-out results and local deployment cost.", "Caption")
                word_table(doc, results_table(models))
            elif block == "{{CNN_STUDY}}":
                for text in cnn_study(models):
                    doc.add_paragraph(text)
            elif block.startswith("{{FIG:"):
                name = block[6:-2]
                if name in figures:
                    figure_number += 1
                    para = doc.add_paragraph()
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    para.paragraph_format.keep_with_next = True
                    width = 5.6 if name in {"dashboard", "detection"} else 6.35
                    para.add_run().add_picture(str(figures[name]), width=Inches(width))
                    caption = doc.add_paragraph(f"Figure {figure_number}. {CAPTIONS[name]}", "Caption")
                    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                substitutions = {"{{ABSTRACT_RESULT}}": result, "{{CONCLUSION_RESULT}}": conclusion,
                                 "{{VERIFICATION}}": evidence_paragraph(verification, dataset)}
                doc.add_paragraph(substitutions.get(block, block))
        if index == 0:
            doc.add_page_break()
            doc.add_heading("Contents", 1)
            for page, (section, _) in enumerate(sections):
                line = doc.add_paragraph(f"{section}\t{5 if page == 0 else page + 6}")
                line.paragraph_format.space_after = Pt(4)
                line.paragraph_format.tab_stops.add_tab_stop(Inches(6.1), alignment=2, leader=1)
    destination = OUTPUT / "AgroVision_AI_Report.docx"
    doc.save(destination)
    print(destination)


if __name__ == "__main__":
    from build_slides import build_slides
    OUTPUT.mkdir(exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)
    dataset, models, verification = experiment()
    figures = make_figures(models)
    build_report(dataset, models, verification, figures)
    build_slides(dataset, models, verification, figures)
