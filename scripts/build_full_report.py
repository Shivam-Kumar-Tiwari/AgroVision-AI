"""Create the editable Phase 4 report and defense handouts from verified evidence."""
import argparse
import re
from pathlib import Path

from build_academic import (
    CAPTIONS, DOCS, MEDIA, ROOT, STUDENT, add_cover, cnn_study, evidence_paragraph,
    pct, report_sections, styled_doc, word_table,
)
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.shared import Inches, Pt

from full_evidence import read_evidence


def pp(value):
    return f"{100 * value:+.2f} pp"


def class_label(value):
    return value.replace("___", " / ").replace("_", " ").strip()


def add_contents(doc, sections):
    doc.add_page_break()
    doc.add_heading("Contents", level=1)
    for index, (title, _) in enumerate(sections):
        paragraph = doc.add_paragraph(f"{title}\t{5 if index == 0 else index + 6}")
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = 1.06
        paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(6.05), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        paragraph.runs[0].font.size = Pt(10.5)


def process_report(output, figures, evidence, verification):
    doc = styled_doc()
    add_cover(doc)
    full = evidence["experiments"]["FULL"]
    quick = evidence["experiments"]["QUICK"]
    full_models, quick_models = full["models"], quick["models"]
    best = max(full_models.values(), key=lambda row: row["accuracy"])
    summary = (
        f"FULL retains {full['dataset']['selected_images']:,} verified unique RGB images, of which "
        f"{full['dataset']['split_counts']['train']:,} were used to train each model. "
        f"On the {best['test_samples']:,}-image FULL test set, the optimized {best['name']} recorded "
        f"{pct(best['accuracy'])} accuracy and {pct(best['macro_f1'])} macro F1. "
        f"It ran at a {best['cpu']['median_ms']:.2f} ms median on the local CPU."
    )
    paragraphs = {
        "ABSTRACT_RESULT": summary,
        "CONCLUSION_RESULT": (
            summary + " All three architectures improved in the shared-image comparison. The optimized FULL CNN "
            "is the preferred implementation for this laptop because it combines the highest measured FULL accuracy "
            "with the smallest model file and the lowest median latency among the tested configurations."
        ),
        "VERIFICATION": evidence_paragraph(verification, full["dataset"]),
    }
    table_number = figure_number = 0

    def table(caption, rows):
        nonlocal table_number
        table_number += 1
        title = doc.add_paragraph(f"Table {table_number}. {caption}", "Caption")
        title.paragraph_format.keep_with_next = True
        word_table(doc, rows)

    def figure(name):
        nonlocal figure_number
        if name in {"dashboard", "detection", "comparison_ui", "analytics_ui"}:
            path = figures / f"{name.removesuffix('_ui')}.png"
        else:
            path = MEDIA / f"{'learning_curves' if name == 'curves' else name}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing figure {name}: {path}")
        figure_number += 1
        line = doc.add_paragraph()
        line.alignment = WD_ALIGN_PARAGRAPH.CENTER
        line.paragraph_format.keep_with_next = True
        width = 5.55 if name in {"dashboard", "detection", "analytics_ui", "comparison_ui"} else 6.30
        line.add_run().add_picture(str(path), width=Inches(width))
        captions = {
            **CAPTIONS,
            "full_confusions": "FULL test confusion matrices on a common logarithmic count scale. Indices are zero-based.",
            "comparison_ui": "Paired comparison in the application using the original shared test images.",
            "analytics_ui": "MobileNetV2 analytics with the frozen-head and fine-tuning stages marked.",
        }
        caption = doc.add_paragraph(f"Figure {figure_number}. {captions[name]}", "Caption")
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def block_section(key):
        if key == "SPLITS":
            rows = [["Experiment", "Eligible sample", "Training", "Validation", "Test"]]
            for dataset in (quick["dataset"], full["dataset"]):
                counts = dataset["split_counts"]
                rows.append([dataset["mode"], f"{dataset['selected_images']:,}",
                             *(f"{counts[key]:,}" for key in ("train", "validation", "test"))])
            table("Frozen experiment sizes.", rows)
            doc.add_paragraph(f"QUICK experiment ID {quick['dataset']['experiment_id']}. FULL experiment ID "
                              f"{full['dataset']['experiment_id']}. All six models preserve the same 38-class order.")
        elif key == "RESULTS":
            for mode, models in (("QUICK", quick_models), ("FULL", full_models)):
                rows = [["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1"]]
                for item in models.values():
                    rows.append([item["name"], *(pct(item[name]) for name in
                                ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"))])
                table(f"{mode} results on {next(iter(models.values()))['test_samples']:,} held-out images.", rows)
            for item in full_models.values():
                interval = item["accuracy_ci"]
                runtime = item["metadata"]["runtime"]
                doc.add_paragraph(
                    f"{item['name']} recorded a FULL accuracy interval of {pct(interval['lower'])} to "
                    f"{pct(interval['upper'])} using group bootstrap. Its committed fitting epochs took "
                    f"{item['training_seconds'] / 60:.1f} minutes on {runtime['device']}."
                )
            doc.add_paragraph("The three FULL exports came from separate Colab training sessions. Each records "
                              "Tesla T4, mixed float16, Python 3.13.16, TensorFlow 2.21.0 and Keras 3.13.2. "
                              "The artifacts identify the runtime and checkpoint. Account identifiers were outside the protocol.")
        elif key == "PAIRED":
            rows = [["Model", "QUICK acc.", "FULL acc.", "QUICK F1", "FULL F1", "Acc. change", "95% interval"]]
            for item in full_models.values():
                before, after, pair = item["quick_shared_test"], item["shared_test"], item["paired"]
                ci = pair["accuracy_delta_ci"]
                rows.append([item["name"], pct(before["accuracy"]), pct(after["accuracy"]), pct(before["macro_f1"]),
                             pct(after["macro_f1"]), pp(pair["accuracy_delta"]), f"{pp(ci['lower'])} to {pp(ci['upper'])}"])
            table("Paired scores on the same 1,686 held-out photos. F1 is macro F1.", rows)
            rows = [["Model", "Images", "Accuracy", "Macro F1"]]
            for item in full_models.values():
                score = item["independent_test"]
                rows.append([item["name"], f"{score['test_samples']:,}", pct(score["accuracy"]), pct(score["macro_f1"])])
            table("FULL results on documented leaf groups absent from QUICK.", rows)
        elif key == "CPU":
            rows = [["Experiment", "Model", "Parameters", "File size", "Median", "P95"]]
            for mode, models in (("QUICK", quick_models), ("FULL", full_models)):
                for item in models.values():
                    cpu = item["cpu"]
                    rows.append([mode, item["name"], f"{cpu['parameters']:,}", f"{cpu['model_bytes'] / 1e6:.2f} MB",
                                 f"{cpu['median_ms']:.2f} ms", f"{cpu['p95_ms']:.2f} ms"])
            table("Batch-one measurements including CPU image preprocessing.", rows)
            cpu = best["cpu"]
            doc.add_paragraph(
                f"Hardware {cpu['hardware']} with {cpu['logical_cpus']} logical processors. The runtime "
                f"recorded Python {cpu['python']}, TensorFlow {cpu['tensorflow']} and Keras {cpu['keras']} "
                "on Windows. The three fixed paired test inputs represent apple scab, grape black rot and "
                "tomato early blight. Their source paths and SHA-256 hashes are recorded in the benchmark JSON."
            )
            doc.add_paragraph(
                f"The optimized FULL CNN is the recommended deployment model. It led the FULL held-out "
                f"test at {pct(best['accuracy'])} and took {cpu['median_ms']:.2f} ms median and {cpu['p95_ms']:.2f} ms "
                "p95. ResNet50 has a substantially larger file and longer CPU latency. The larger architectures "
                "remain useful research comparisons and may differ on unseen field data."
            )
        elif key == "LEARNING":
            for item in full_models.values():
                history = item["history"]
                best_row = next(row for row in history if row["epoch"] == item["metadata"]["best_epoch"])
                end = history[-1]
                doc.add_paragraph(
                    f"{item['name']} selected epoch {best_row['epoch']} of {len(history)}. Validation loss "
                    f"was {best_row['val_loss']:.3f} at selection and {end['val_loss']:.3f} at the last epoch. "
                    f"The selected epoch recorded {pct(best_row['accuracy'])} training and "
                    f"{pct(best_row['val_accuracy'])} validation accuracy."
                )
            doc.add_paragraph("Both transfer models selected a fine-tuned checkpoint after their frozen-head stage. "
                              "Continued fitting after the minimum validation loss produced a less favorable validation result. "
                              "Augmentation changes the training images, so the accuracy gap alone cannot diagnose overfitting.")
        elif key == "ERRORS":
            classes = full["dataset"]["class_names"]
            for item in full_models.values():
                hardest = min(classes, key=lambda name: item["report"][name]["f1-score"])
                row = item["report"][hardest]
                wrong = item["matrix"]
                count, actual, predicted = max((value, i, j) for i, line in enumerate(wrong)
                                               for j, value in enumerate(line) if i != j)
                doc.add_paragraph(
                    f"{item['name']} had its lowest F1 on {class_label(hardest)} "
                    f"({pct(row['f1-score'])}, support {row['support']:.0f}). Its most frequent directional "
                    f"error was {class_label(classes[actual])} predicted as {class_label(classes[predicted])} ({count} images)."
                )
            doc.add_paragraph("Training support ranges from 104 to 3,853 images per category in FULL. "
                              "Macro F1 complements accuracy by weighting each test-supported class equally.")
        elif key == "CNN_STUDY":
            baseline = evidence["baseline"]
            original = {**baseline["metrics"], "metadata": baseline["metadata"], "history": baseline["history"]}
            for paragraph in cnn_study({"custom_cnn_baseline": original, "custom_cnn": quick_models["custom_cnn"]}):
                doc.add_paragraph(paragraph)
        else:
            doc.add_paragraph(paragraphs[key])

    sections = report_sections()
    for index, (title, body) in enumerate(sections):
        doc.add_page_break()
        doc.add_heading(title, 1)
        for block in re.split(r"\n\n+", body):
            if block.startswith("|"):
                rows = [[cell.strip() for cell in line.strip("|").split("|")]
                        for line in block.splitlines() if not line.startswith("| ---")]
                table(f"{title}.", rows)
            elif block.startswith("{{FIG:"):
                figure(block[6:-2])
            elif block.startswith("{{"):
                block_section(block[2:-2])
            else:
                doc.add_paragraph(block)
        if index == 0:
            add_contents(doc, sections)
    doc.save(output / "AgroVision_AI_Report.docx")


def build_handouts(output, evidence):
    doc = styled_doc()
    doc.add_heading("AgroVision AI Viva Preparation", 0)
    doc.core_properties.title = "AgroVision AI Viva Preparation"
    doc.add_paragraph(f"{STUDENT['name']} · {STUDENT['roll_number']} · Academic Session {STUDENT['academic_session']}")
    doc.add_paragraph("Practice explaining the evaluation and deployment decisions in your own words.")
    source = (DOCS / "VIVA_PREPARATION.md").read_text(encoding="utf-8")
    questions = re.findall(r"^(\d+)\. \*\*(.*?)\*\* (.+)$", source, flags=re.MULTILINE)
    if len(questions) < 75:
        raise ValueError("The viva document requires at least 75 numbered questions and answers.")
    for number, question, answer in questions:
        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.keep_together = True
        paragraph.add_run(f"{number}. {question} ").bold = True
        paragraph.add_run(answer)
    doc.save(output / "AgroVision_AI_Viva_Preparation.docx")

    revision = styled_doc()
    revision.core_properties.title = "AgroVision AI Quick Revision"
    revision.add_heading("AgroVision AI Quick Revision", 0)
    revision.add_paragraph(f"{STUDENT['name']} · {STUDENT['roll_number']}")
    revision.add_heading("Dataset and phases", 2)
    revision.add_paragraph("QUICK has 11,227 selected images. FULL has 54,284 unique RGB images split into "
                           "37,352 training, 8,435 validation and 8,497 test images. Both retain 38 classes and 14 crops. "
                           "Phase 1 introduced MobileNetV2, Phase 2 added the baseline CNN and ResNet50, Phase 3 "
                           "raised CNN accuracy from 38.91% to 93.36%, and Phase 4 expanded the corpus.")
    revision.add_heading("Measured results", 2)
    rows = [["FULL model", "Test acc.", "Macro F1", "Paired acc. gain", "CPU median"]]
    for item in evidence["experiments"]["FULL"]["models"].values():
        rows.append([item["name"], pct(item["accuracy"]), pct(item["macro_f1"]),
                     pp(item["paired"]["accuracy_delta"]), f"{item['cpu']['median_ms']:.2f} ms"])
    word_table(revision, rows)
    revision.add_paragraph("Use the optimized FULL CNN for the laptop demo. The paired gains use the same "
                           "1,686 images. The independent subset contains 1,743 images from 355 documented groups "
                           "and covers 25 classes.")
    revision.add_heading("What to explain", 2)
    revision.add_paragraph("Training fits weights. Validation loss selects a checkpoint within a stage, and validation macro F1 selects "
                           "between stages. Test images estimate held-out performance. Leaf grouping reduces leakage. Macro F1 equally "
                           "weights classes. P95 summarizes the slower end of inference.")
    revision.add_heading("Demo and limitations", 2)
    revision.add_paragraph("Run Start_AgroVision.cmd, select FULL and choose a held-out sample in Leaf detection. Explain the three "
                           "scores, open Model comparison and switch to QUICK. Controlled backgrounds and incomplete leaf grouping "
                           "limit generalization. Confidence ranks labels and does not independently establish correctness.")
    revision.save(output / "AgroVision_AI_Quick_Revision.docx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screenshots", type=Path, default=ROOT / "docs" / "screenshots")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = read_evidence()
    from json import loads
    verification = loads((args.screenshots / "demo-verification.json").read_bytes())
    if len(verification["predictions"]) != 6:
        raise ValueError("Capture verified browser predictions for all six models before generating the report.")
    process_report(args.output, args.screenshots, data, verification)
    build_handouts(args.output, data)
    print(f"Generated the report and defense documents in {args.output}")


if __name__ == "__main__":
    main()
