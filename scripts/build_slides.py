"""Editable PowerPoint output for the AgroVision academic experiment."""
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from build_academic import MODEL_NAMES, OUTPUT, ROOT, STUDENT, TITLE, evidence_paragraph, latency_summary, pct, results_table, run_summary

INK, GREEN, MUTED = "12241B", "117650", "4B6357"
PAPER, MINT, LINE = "F5F9F6", "DDF3E7", "CCDDD3"
W, H = 13.333, 7.5
COVER_FOOTER = f"{STUDENT['project_name']}  /  {STUDENT['course']} {STUDENT['project_type']}  /  {STUDENT['academic_session']}"


def color(code):
    return RGBColor.from_string(code)


def text(slide, body, x, y, w, h, size=20, fill=INK, bold=False, align=PP_ALIGN.LEFT):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = shape.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Pt(0)
    frame.margin_top = frame.margin_bottom = Pt(0)
    for index, line in enumerate(body.split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.font.name = "Calibri"
        paragraph.font.bold = bold
        paragraph.font.size = Pt(size)
        paragraph.font.color.rgb = color(fill)
        paragraph.text = line
    return shape


def rect(slide, x, y, w, h, fill, kind=MSO_SHAPE.RECTANGLE):
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    return shape


def slide_frame(deck, title, sub=""):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(PAPER)
    text(slide, title, 0.73, 0.52, 11.85, 0.68, 36, INK, True)
    rect(slide, 0.75, 1.33, 11.85, 0.025, LINE)
    if sub:
        text(slide, sub, 0.75, 1.53, 11.6, 0.55, 17, MUTED)
    text(slide, COVER_FOOTER, 0.75, 7.06, 7, 0.22, 9, MUTED)
    text(slide, f"{len(deck.slides):02d}", 11.85, 7.06, 0.7, 0.22, 9, MUTED, align=PP_ALIGN.RIGHT)
    return slide


def columns(slide, values, y=2.15):
    width = 11.8 / len(values)
    for i, (heading, detail) in enumerate(values):
        x = 0.77 + i * width
        rect(slide, x, y, 0.55, 0.06, GREEN)
        text(slide, heading, x, y + 0.25, width - 0.4, 0.58, 22, INK, True)
        text(slide, detail, x, y + 1.02, width - 0.42, 2.75, 19, MUTED)


def stack(slide, entries, start=2.08, step=1.10):
    for index, (heading, detail) in enumerate(entries):
        y = start + index * step
        rect(slide, 0.78, y + 0.09, 0.1, 0.1, GREEN)
        text(slide, heading, 1.0, y, 3.22, 0.45, 20, INK, True)
        text(slide, detail, 4.42, y, 8.0, 0.68, 17, MUTED)
        rect(slide, 1.0, y + 0.77, 11.2, 0.012, LINE)


def flow(slide, labels):
    for i, label in enumerate(labels):
        x = 0.77 + i * 3.0
        rect(slide, x, 2.72, 2.62, 0.95, MINT)
        text(slide, label, x + 0.1, 2.96, 2.42, 0.55, 17, GREEN, True, PP_ALIGN.CENTER)
        if i < len(labels) - 1:
            rect(slide, x + 2.70, 3.09, 0.24, 0.17, GREEN, MSO_SHAPE.RIGHT_ARROW)


def scorecard(slide, rows):
    table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(0.80), Inches(2.2), Inches(11.72), Inches(2.32)).table
    for col, width in enumerate((3.35, 2.05, 2.05, 2.05, 2.22)):
        table.columns[col].width = Inches(width)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = color("16634A" if i == 0 else ("ECF5EF" if i % 2 else "FFFFFF"))
            cell.margin_left = Inches(0.13)
            cell.margin_top = Inches(0.10)
            cell.text = value
            p = cell.text_frame.paragraphs[0]
            p.font.name, p.font.size = "Calibri", Pt(18)
            p.font.color.rgb = color("FFFFFF" if i == 0 else INK)
            p.font.bold = i == 0 or j == 0


def add_chart(slide, models):
    chart_data = CategoryChartData()
    chart_data.categories = [model["name"] for model in models.values()]
    chart_data.add_series("Accuracy", [item["accuracy"] for item in models.values()], "0%")
    chart_data.add_series("Macro F1", [item["macro_f1"] for item in models.values()], "0%")
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.78), Inches(2.02),
                                   Inches(8.55), Inches(4.53), chart_data).chart
    chart.has_legend = False
    chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = 0, 1
    chart.value_axis.major_unit = 0.2
    chart.value_axis.tick_labels.number_format = "0%"
    chart.value_axis.tick_labels.font.size = Pt(13)
    chart.category_axis.tick_labels.font.size = Pt(14)
    chart.value_axis.major_gridlines.format.line.color.rgb = color(LINE)
    chart.plots[0].gap_width = 145
    for index, (series, label, fill) in enumerate(zip(chart.series, ("Accuracy", "Macro F1"), ("168458", "6C80A6"))):
        series.format.fill.solid()
        series.format.fill.fore_color.rgb = color(fill)
        y = 5.19 + index * 0.36
        rect(slide, 9.65, y + 0.06, 0.16, 0.16, fill)
        text(slide, label, 9.92, y, 2.25, 0.27, 13, MUTED)
    if models:
        test_samples = next(iter(models.values()))["test_samples"]
        text(slide, f"{test_samples:,}", 9.65, 2.65, 2.75, 0.75, 38, GREEN, True)
        text(slide, "Held-out images", 9.65, 3.52, 2.75, 0.45, 17, MUTED)
        text(slide, "Shared test split", 9.65, 4.25, 2.62, 0.9, 17, INK)


def screenshot(slide, path, heading, detail):
    if path:
        pic = slide.shapes.add_picture(str(path), Inches(0.77), Inches(1.72), width=Inches(7.75))
        assert pic.top + pic.height <= Inches(6.85)
    text(slide, heading, 8.82, 2.12, 3.62, 0.65, 22, GREEN, True)
    text(slide, detail, 8.82, 2.92, 3.62, 3.1, 17, MUTED)


def cover_text(slide):
    text(slide, STUDENT["project_name"], 0.77, 0.49, 5.9, 0.36, 20, "84DEB0", True)
    title = TITLE.replace("Plant Disease", "\nPlant Disease").replace("Using Leaf", "\nUsing Leaf")
    text(slide, title, 0.75, 1.03, 5.91, 1.85, 33, "F3FAF5", True)
    text(slide, "Submitted by:", 0.78, 3.02, 5.65, 0.27, 15, "84DEB0", True)
    text(slide, STUDENT["name"], 0.78, 3.34, 5.65, 0.39, 23, "F3FAF5", True)
    text(slide, f"Roll No.: {STUDENT['roll_number']}\n{STUDENT['course']} — {STUDENT['year']}\n"
         f"{STUDENT['semester']} | Section {STUDENT['section']}", 0.78, 3.82, 5.65, 0.87, 16, "C5D8CC")
    text(slide, "Under the Guidance of:", 0.78, 4.93, 5.65, 0.26, 15, "84DEB0", True)
    text(slide, STUDENT["guide"], 0.78, 5.24, 5.65, 0.33, 18, "F3FAF5", True)
    text(slide, f"Department of {STUDENT['department']}\n{STUDENT['university']}\n"
         f"Academic Session: {STUDENT['academic_session']}", 0.78, 6.06, 5.86, 0.91, 15, "C5D8CC")


def build_slides(dataset, models, verification, figures):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(W), Inches(H)
    deck.core_properties.title = TITLE
    deck.core_properties.author = STUDENT["name"]
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color("11261C")
    hero = ROOT / "frontend" / "src" / "assets" / "botanical-leaf.png"
    if hero.is_file():
        picture = slide.shapes.add_picture(str(hero), Inches(6.68), 0, Inches(6.653), Inches(7.5))
        with Image.open(hero) as source:
            visible = (6.653 / 7.5) / (source.width / source.height)
        picture.crop_left = max(0.0, 1 - visible)
    rect(slide, 0, 0, 6.72, 7.5, "11261C")
    cover_text(slide)

    slide = slide_frame(deck, "Leaf images can support plant health screening", "AgroVision AI combines a controlled classification study with a local application.")
    columns(slide, (("Visible patterns", "Spots, discoloration and texture can offer clues about plant health."),
                    ("Practical workflow", "Upload a JPG or PNG and inspect ranked crop-condition scores."),
                    ("Local demonstration", "An evaluated Keras artifact runs on a Windows CPU.")))

    slide = slide_frame(deck, "The problem is a 38-class crop and condition task", "A reproducible comparison has to account for the data split and the resources used to deploy the model.")
    stack(slide, (("Closed-set prediction", "Choose from the crop and condition pairs available in PlantVillage."),
                  ("Potential leakage", "Different views of a physical leaf can appear similar across a random image split."),
                  ("Field conditions", "Natural backgrounds and new crop varieties can shift the input distribution."),
                  ("Deployment cost", "Measure model size and CPU timing alongside held-out accuracy.")))

    slide = slide_frame(deck, "One split supports three model comparisons")
    stack(slide, (("Prepare", "Validate color images, remove duplicates and freeze a seeded group-aware split."),
                  ("Train", "Fit a Custom CNN and use ImageNet transfer learning for MobileNetV2 and ResNet50."),
                  ("Evaluate", "Measure accuracy, macro F1 and per-class behavior on held-out images."),
                  ("Deploy", "Import an evaluated model and verify predictions with local CPU inference.")))

    slide = slide_frame(deck, "Prior research informed the model and split choices")
    stack(slide, (("PlantVillage [1, 2]", "Open leaf image benchmark and the motivation for keeping views of a leaf together."),
                  ("Convolutional baselines [3]", "Successive feature blocks learn local image cues."),
                  ("Residual learning [4]", "Skip connections support deeper feature extraction."),
                  ("MobileNetV2 [5]", "Inverted residuals and depthwise filtering support efficient classification.")))

    slide = slide_frame(deck, "PlantVillage is a controlled color benchmark", "Published figures describe the collection. The training export records the actual selected images.")
    for index, (value, label) in enumerate((("54,306", "Published images"), ("14", "Crop species"), ("38", "Crop-condition classes"))):
        x = 0.8 + index * 4.1
        text(slide, value, x, 2.55, 3.65, 1.0, 48, GREEN, True)
        text(slide, label, x, 3.59, 3.7, 0.55, 19, MUTED)
    active = f"{dataset['selected_images']:,} selected images in the active {dataset['mode']} experiment." if dataset else "Experiment sample counts are pending import."
    text(slide, f"Source ZIP contained 54,305 color files before validation.\n{active}", 0.8, 4.85, 11.48, 1.05, 19, INK)

    slide = slide_frame(deck, "One artifact connects training and deployment")
    flow(slide, ("Colab or local CPU", "Evaluated model ZIP", "FastAPI CPU service", "React workspace"))
    text(slide, "Manifest hashes, class order and preprocessing travel with each evaluated model.", 0.81, 4.60, 11.85, 0.75, 21, MUTED)

    slide = slide_frame(deck, "Known views of one leaf stay in one partition", "Exact decoded pixel hashes and the authors’ leaf map are applied before splitting.")
    flow(slide, ("Verify files", "Group leaf views", "Select by class", "Freeze partitions"))
    text(slide, "Target split 70% training, 15% validation and 15% test. Seed 42.", 0.81, 4.57, 11.7, 0.65, 21, INK)
    text(slide, "Training augmentation uses horizontal flips, slight rotations and small zoom changes.", 0.81, 5.35, 11.7, 0.65, 18, MUTED)

    slide = slide_frame(deck, "Three networks share the same task and test split", "The saved models embed the architecture-specific image transformation.")
    columns(slide, (("Optimized CNN", "Four convolution blocks with 32, 64, 128 and 256 channels. Trained from scratch. The original CNN is archived."),
                    ("MobileNetV2", "Frozen ImageNet backbone with inverted residuals. First deployment candidate."),
                    ("ResNet50", "Frozen ImageNet residual backbone. Deeper alternative for the controlled study.")))

    slide = slide_frame(deck, "Validation loss selects the deployable checkpoint")
    optimized = models.get("custom_cnn", {}).get("metadata", {}).get("validation_selection")
    if optimized:
        extended = next(row for row in optimized["candidates"] if row["variant"] == "extended_baseline")
        winner = optimized["winner"]
        stack(slide, (("Training hardware", "MobileNetV2 trained on CPU. ResNet50 and the CNN candidates trained on Tesla T4."),
                      ("Longer baseline", f"The extended three-block run reached {pct(extended['accuracy'])} validation accuracy."),
                      ("Four-block candidate", f"Epoch {winner['epoch']} reached {pct(winner['accuracy'])} validation accuracy and {pct(winner['macro_f1'])} macro F1."),
                      ("Held-out evaluation", "Phase 3 used the locked validation winner. All scores use the same 1,686 test images.")))
    else:
        stack(slide, (("Runtime", "MobileNetV2 trained on Windows CPU. Custom CNN and ResNet50 trained on a Colab Tesla T4."),
                      ("Optimization", "Adam, sparse categorical cross-entropy and batches of 32."),
                      ("Recovery", "Completed epochs are checkpointed in Google Drive."),
                      ("Export", "The selected float32 graph is evaluated and packaged for CPU inference.")))

    slide = slide_frame(deck, "Held-out results come from the active experiment", run_summary(dataset, models))
    if models:
        add_chart(slide, models)
    else:
        text(slide, "Evaluation pending", 0.8, 3.0, 11, 0.65, 28, GREEN, True)

    slide = slide_frame(deck, "The scorecard combines classification and resource costs")
    scorecard(slide, results_table(models))
    text(slide, latency_summary(models) + " The original CNN timing is archived from Phase 2.",
         0.81, 5.12, 11.42, 0.85, 17, MUTED)

    slide = slide_frame(deck, "Benchmark and experiment counts stay visible")
    screenshot(slide, figures.get("dashboard"), "Local workspace",
               "The app reports whether evaluated models are available and links to detection, comparison and analytics.")

    slide = slide_frame(deck, "Leaf detection returns the model’s top three scores")
    screenshot(slide, figures.get("detection"), "Held-out demonstration", evidence_paragraph(verification, dataset))

    slide = slide_frame(deck, "Field validation is the next research step")
    columns(slide, (("Field images", "Collect independent photos across backgrounds, lighting conditions and devices."),
                    ("Decision quality", "Study confidence calibration and abstention for unfamiliar inputs."),
                    ("Repeatability", "Repeat the study with additional splits and harmonized training hardware and precision.")))

    slide = slide_frame(deck, "References")
    stack(slide, (("[1] Dataset", "Hughes and Salathé. Open plant health image repository. arXiv:1511.08060."),
                  ("[2] PlantVillage study", "Mohanty, Hughes and Salathé. Frontiers in Plant Science. DOI 10.3389/fpls.2016.01419."),
                  ("[3] CNN background", "Krizhevsky et al. NeurIPS 2012. Simonyan and Zisserman. arXiv:1409.1556."),
                  ("[4, 5] Transfer models", "He et al. CVPR 2016. DOI 10.1109/CVPR.2016.90. Sandler et al. CVPR 2018. DOI 10.1109/CVPR.2018.00474.")),
          start=1.75, step=1.15)
    path = OUTPUT / "AgroVision_AI_Presentation.pptx"
    deck.save(path)
    print(path)
