"""Render thumbnails for review and verify the editable package and PDF page mapping."""
import argparse
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from docx import Document
from PIL import Image, ImageDraw
from pypdf import PdfReader
import pypdfium2 as pdfium


def contact_sheet(images, target, columns, width, height):
    sheet = Image.new("RGB", (columns * (width + 12), ((len(images) + columns - 1) // columns) * (height + 26)), "#e4ebe6")
    draw = ImageDraw.Draw(sheet)
    for index, image in enumerate(images):
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        x = (index % columns) * (width + 12) + 6
        y = (index // columns) * (height + 26) + 5
        sheet.paste(image, (x, y))
        draw.text((x, y + height + 3), str(index + 1), fill="#193328")
    sheet.save(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("rendered", type=Path)
    args = parser.parse_args()
    target = args.folder
    qa = args.rendered
    qa.mkdir(parents=True, exist_ok=True)
    pdf_path = target / "AgroVision_AI_Report.pdf"
    pdf = PdfReader(pdf_path)
    doc = Document(target / "AgroVision_AI_Report.docx")
    deck_path = target / "AgroVision_AI_Presentation.pptx"
    with ZipFile(deck_path) as deck:
        assert deck.testzip() is None
        slides = [name for name in deck.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]
        cover = ElementTree.fromstring(deck.read("ppt/slides/slide1.xml"))
        cover_values = " ".join(cover.itertext())
        assert all(value in cover_values for value in ("Shivam Kumar",
                                                        "Dev Bhoomi Uttarakhand University",))
        if (target / "AgroVision_AI_Quick_Revision.pdf").is_file():
            assert len(slides) == 22
            assert any(name.endswith(".xlsx") and name.startswith("ppt/embeddings/") for name in deck.namelist())
        else:
            assert len(slides) == 16
    assert 25 <= len(pdf.pages) <= 42, "Unexpected report length"
    headings = [para.text for para in doc.paragraphs if para.style.name == "Heading 1"]
    pages = {}
    for index, page in enumerate(pdf.pages, 1):
        lines = [line.strip() for line in page.extract_text().splitlines() if line.strip()]
        for start in range(min(3, len(lines))):
            for length in (1, 2):
                text = " ".join(lines[start:start + length])
                if text in headings:
                    pages[text] = index
    assert set(headings) == set(pages), (set(headings) - set(pages))
    contents = [p.text.split("\t") for p in doc.paragraphs if "\t" in p.text]
    if contents:
        assert all(pages[title] == int(page) for title, page in contents), pages
    else:
        toc = "\n".join(page.extract_text() for page in pdf.pages if "Contents" in page.extract_text())
        for title in headings:
            assert re.search(re.escape(title) + r"[.\s]*" + str(pages[title]) + r"\b", toc), (title, pages[title])
    drawing = pdfium.PdfDocument(pdf_path)
    images = []
    for index in range(len(drawing)):
        page = drawing[index]
        image = page.render(scale=1.3).to_pil().convert("RGB")
        pages_dir = qa / "report-pages"
        pages_dir.mkdir(exist_ok=True)
        image.save(pages_dir / f"page-{index + 1:02}.png")
        if page_index := next((n for n in ("Experimental Results", "Software Testing and Demonstration", "Paired Evaluation and Independent Leaf Groups",
                                          "Learning Curves", "Comparison and Analytics Views", "Confusion Matrices and Difficult Classes", "Contents")
                               if pages.get(n) == index + 1), None):
            image.save(qa / (page_index.replace(" ", "_") + ".png"))
        images.append(image)
        page.close()
    contact_sheet(images, qa / "report-review.png", 7, 168, 238)
    ppt_renders = sorted(
        (path for path in qa.glob("*.PNG") if re.fullmatch(r"Slide\d+\.png", path.name, re.IGNORECASE)),
        key=lambda path: int(re.search(r"\d+", path.stem).group()),
    )
    assert len(ppt_renders) == len(slides), (len(ppt_renders), len(slides))
    with_images = [Image.open(path).convert("RGB") for path in ppt_renders]
    contact_sheet(with_images, qa / "slides-review.png", 4, 300, 169)
    for caption, handout in (("revision", target / "AgroVision_AI_Quick_Revision.pdf"), ("viva", qa / "viva-review.pdf")):
        if handout.is_file():
            pdf_doc = pdfium.PdfDocument(handout)
            if caption == "revision":
                assert len(pdf_doc) == 1, "Revision sheet must fit a single page"
            thumbs = []
            for index in range(len(pdf_doc)):
                page = pdf_doc[index]
                image = page.render(scale=1.3).to_pil().convert("RGB")
                image.save(qa / f"{caption}-{index + 1:02}.png")
                thumbs.append(image)
                page.close()
            contact_sheet(thumbs, qa / f"{caption}-review.png", min(5, len(thumbs)), 208, 294)
    print(f"{len(pdf.pages)} report pages, validated contents and {len(slides)} editable slides")


if __name__ == "__main__":
    main()
