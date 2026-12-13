"""Recompose the two retained vector panels of the population figure."""
import argparse
import fitz
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');a=p.parse_args()
src=fitz.open(a.source);out=fitz.open();page=out.new_page(width=468,height=207)
for clip,dest,x,y,label in [(fitz.Rect(234,0,468,207),fitz.Rect(0,0,234,207),31.516,20.298,'A'),(fitz.Rect(0,207,234,414),fitz.Rect(234,0,468,207),268.211,17.126,'B')]:
    page.show_pdf_page(dest,src,0,clip=clip,keep_proportion=False)
    page.draw_rect(fitz.Rect(x-1,y-12,x+11,y+4),color=None,fill=(1,1,1),overlay=True)
    page.insert_text((x,y),label,fontsize=12,fontname='hebo',color=(20/255,42/255,56/255))
out.save(a.output,garbage=4,deflate=True)
