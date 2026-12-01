import sys
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

path = sys.argv[1]
doc = Document(path)

body = doc.element.body
for child in body.iterchildren():
    if child.tag.endswith('}p'):
        p = Paragraph(child, doc)
        text = p.text.strip()
        if text:
            print(f"[{p.style.name}] {text}")
    elif child.tag.endswith('}tbl'):
        t = Table(child, doc)
        print("[表格]")
        for row in t.rows:
            cells = []
            for c in row.cells:
                cells.append(c.text.replace("\n", " / ").strip())
            print("  | " + " | ".join(cells))
        print("[/表格]")
