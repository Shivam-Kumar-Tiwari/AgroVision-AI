"""Update only the identity-related parts of the existing Word and PowerPoint files."""
from copy import deepcopy

from docx import Document
from pptx import Presentation

from build_academic import OUTPUT, STUDENT, TITLE, add_cover, apply_report_identity, styled_doc
from build_slides import COVER_FOOTER, cover_text


def update_report():
    path = OUTPUT / "AgroVision_AI_Report.docx"
    doc = Document(path)
    front = styled_doc()
    add_cover(front)
    abstract = next(p for p in doc.paragraphs if p.style.name == "Heading 1" and p.text == "Abstract")
    anchor = abstract._p.getprevious()
    body = doc._element.body
    for node in list(body)[:body.index(anchor)]:
        body.remove(node)
    for node in list(front._element.body)[:-1]:
        anchor.addprevious(deepcopy(node))
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            if "student information placeholders" in run.text:
                run.text = run.text.replace(
                    "The frontend also documents the student information placeholders and model import procedure.",
                    "The About page displays the student’s academic details and the model import procedure.",
                )
    apply_report_identity(doc)
    doc.save(path)


def update_presentation():
    path = OUTPUT / "AgroVision_AI_Presentation.pptx"
    deck = Presentation(path)
    slide = deck.slides[0]
    for shape in list(slide.shapes):
        if shape.has_text_frame and shape.text:
            shape._element.getparent().remove(shape._element)
    cover_text(slide)
    for slide in list(deck.slides)[1:]:
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.startswith("AgroVision AI  /  B.Tech CSE "):
                shape.text_frame.paragraphs[0].runs[0].text = COVER_FOOTER
    deck.core_properties.author = STUDENT["name"]
    deck.core_properties.title = TITLE
    deck.save(path)


if __name__ == "__main__":
    update_report()
    update_presentation()
