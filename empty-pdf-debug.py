import pymupdf

doc = pymupdf.open("data/raw/TCB#1_queenie.pdf")
for page in doc:
    text = page.get_text()
    print(text[:1000])