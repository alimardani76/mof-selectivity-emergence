from pathlib import Path
import csv, fitz
base=Path(__file__).parent
rows=list(csv.DictReader((base/'M085_ELECTROSTATIC_UPDATE.csv').open()))
vals={r['cohort']:float(r['electrostatic_enhancement_contrast']) for r in rows}
assert [r['cohort'] for r in rows]==['original50k','new50k','combined9_50k']
original=fitz.open(base/'original_figure4.pdf')
width=original[0].rect.width
# Remove the old C text, so it is not present as hidden text in the resulting PDF.
original[0].add_redact_annot(fitz.Rect(0,242,width,original[0].rect.height),fill=False)
original[0].apply_redactions(images=0, graphics=0, text=0)
out=fitz.open();p=out.new_page(width=width,height=359)
# Original A and B retained at exactly their original scale.
p.show_pdf_page(fitz.Rect(0,0,width,242),original,0,clip=fitz.Rect(0,0,width,242))
from matplotlib import font_manager
regular=font_manager.findfont(font_manager.FontProperties(family=['Arimo','Arial','Liberation Sans']))
bold=font_manager.findfont(font_manager.FontProperties(family=['Arimo','Arial','Liberation Sans'],weight='bold'))
p.insert_font(fontname='arimo',fontfile=regular);p.insert_font(fontname='arimob',fontfile=bold)
dark=(20/255,42/255,56/255)
def txt(x,y,s,size=8.5,b=False,c=(0,0,0)):
    p.insert_text((x,y),s,fontsize=size,fontname='arimob' if b else 'arimo',color=c)
# Keep C values from the original figure; original-cohort contrast clearly labeled.
txt(6,258,'C',12,True,dark)
for x,value,label in [(45,'0.258','Geometry distance'),(190,'0.00574','|Δ WCA ln S|'),(335,'1.860','Original ΔE')]:
    txt(x,278,value,15,True,dark);txt(x,293,label,8.2)
txt(6,312,'D',12,True,dark)
txt(45,312,'Electrostatic enhancement ratio: M085 sampling sensitivity',9,True,dark)
for x,cohort,label in [(45,'original50k','Original (3 seeds)'),(190,'new50k','Fresh (6 seeds)'),(335,'combined9_50k','Combined (9 seeds)')]:
    txt(x,334,f'{vals[cohort]:.2f}×',14,True,dark);txt(x,347,label,8.2)
dest=base.parents[2]/'generated/figures/fig4_matched_contrast.pdf'
dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists(): dest.unlink()
out.save(dest,garbage=4,deflate=True)
