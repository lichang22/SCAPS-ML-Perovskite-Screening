"""Remove only the obsolete panel label from the archived vector figure.
Run: python plot_Fig8_Remove_Panel_Label.py
Requires: pip install pymupdf
Optional argument: path to the original standalone Fig. 8 PDF (with label).
This is a PDF vector edit, not a recalculation of SCAPS results.
"""
from pathlib import Path
import argparse
import fitz

HERE = Path(__file__).resolve().parent
STEM = 'Fig7a_Original_Database_SQ_Minimal_v3_Bold'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', nargs='?', type=Path,
                    default=HERE / 'Fig8_original_with_panel_a.pdf')
    args = ap.parse_args()
    dest = HERE / (STEM + '.pdf')
    if args.source.resolve() == dest.resolve():
        raise ValueError('Use a separate original PDF, not the output file.')
    with fitz.open(args.source) as doc:
        if len(doc) != 1:
            raise ValueError('Expected one standalone figure page.')
        page = doc[0]
        # Match only the independent panel label in the upper-left margin.
        hits = []
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines', []):
                if ''.join(s['text'] for s in line['spans']).strip() == '(a)':
                    r = fitz.Rect(line['bbox'])
                    if r.x0 < page.rect.width * .2 and r.y0 < page.rect.height * .2:
                        hits.append(r)
        if len(hits) != 1:
            raise ValueError(f'Expected exactly one upper-left (a) label, found {len(hits)}.')
        # Remove text only; do not remove any lines, markers, or images.
        page.add_redact_annot(hits[0], fill=False, cross_out=False)
        page.apply_redactions(images=0, graphics=0, text=0)
        doc.save(dest, garbage=4, deflate=True)
    with fitz.open(dest) as doc:
        page = doc[0]
        page.get_pixmap(dpi=1200, alpha=False).save(HERE / (STEM + '.png'))
        (HERE / (STEM + '.svg')).write_text(page.get_svg_image(text_as_path=True), encoding='utf-8')
        page.get_pixmap(dpi=240, alpha=False).save(HERE / 'Preview.png')
    print('Saved PDF, SVG and 1200 dpi PNG in:', HERE)

if __name__ == '__main__':
    main()
