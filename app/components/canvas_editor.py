"""
app/components/canvas_editor.py
Generates the HTML5 canvas bounding-box editor embedded via st.components.
"""

import json
from PIL import Image
import cv2

from config.settings import CLASS_NAMES, CLASS_COLORS
from app.utils.drawing import pil_to_b64


def canvas_editor_html(image_bgr, existing_boxes: list) -> tuple[str, int]:
    """
    Build the HTML string for the drag-to-draw bounding box editor.

    Returns:
        (html_string, canvas_display_height_px)
    """
    img_h, img_w = image_bgr.shape[:2]
    scale = min(1.0, 700 / img_w)
    dw = int(img_w * scale)
    dh = int(img_h * scale)

    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).resize((dw, dh))
    img_b64 = pil_to_b64(pil_img)

    scaled = [
        {
            "cls": int(b[0]),
            "x":   int(b[1] * scale),
            "y":   int(b[2] * scale),
            "w":   int((b[3] - b[1]) * scale),
            "h":   int((b[4] - b[2]) * scale),
        }
        for b in existing_boxes
    ]

    cjs = json.dumps(CLASS_COLORS)
    bjs = json.dumps(scaled)
    njs = json.dumps(CLASS_NAMES)

    html = f"""<!DOCTYPE html><html><head><style>
*{{box-sizing:border-box;margin:0;padding:0;}}
body{{background:#0d0d0d;font-family:monospace;color:#e8e8e0;padding:8px;}}
canvas{{cursor:crosshair;border:1px solid #333;display:block;}}
#panel{{background:#111;border:1px solid #333;border-radius:4px;padding:10px;margin-top:8px;}}
#panel h4{{font-size:13px;margin-bottom:8px;color:#aaa;}}
.row{{display:flex;align-items:center;gap:8px;margin:5px 0;background:#1a1a1a;padding:6px 10px;border-radius:3px;border-left:3px solid #555;}}
.row span{{flex:1;font-size:11px;color:#888;}}
.row select{{background:#222;color:#e8e8e0;border:1px solid #444;padding:3px 6px;border-radius:3px;font-size:12px;}}
.row button{{background:#2b0d0d;border:1px solid #ff4040;color:#ff4040;padding:2px 8px;border-radius:3px;cursor:pointer;font-size:11px;}}
.row button:hover{{background:#ff4040;color:#000;}}
#json-out{{width:100%;margin-top:10px;background:#0a0a0a;border:1px solid #333;color:#2fff7e;padding:8px;font-size:11px;border-radius:3px;min-height:40px;word-break:break-all;}}
</style></head><body>
<canvas id="c" width="{dw}" height="{dh}"></canvas>
<div id="panel">
  <h4>📦 Boxes — Left-drag=draw | Right-click=delete</h4>
  <div id="list"><span style="color:#555">No boxes yet</span></div>
  <div id="json-out">[]</div>
</div>
<script>
const C=document.getElementById('c'),ctx=C.getContext('2d');
const SCALE={scale},NAMES={njs},CLRS={cjs};
let boxes={bjs},drag=false,sx=0,sy=0,cur=null;
const img=new Image();
img.onload=()=>{{draw();refresh();}};
img.src='data:image/jpeg;base64,{img_b64}';
function hexRgba(h,a){{return `rgba(${{parseInt(h.slice(1,3),16)}},${{parseInt(h.slice(3,5),16)}},${{parseInt(h.slice(5,7),16)}},${{a}})`;}}
function draw(){{
  ctx.clearRect(0,0,C.width,C.height);ctx.drawImage(img,0,0);
  boxes.forEach((b,i)=>{{
    const c=CLRS[b.cls]||'#fff';ctx.strokeStyle=c;ctx.lineWidth=2.5;ctx.fillStyle=hexRgba(c,.12);
    ctx.fillRect(b.x,b.y,b.w,b.h);ctx.strokeRect(b.x,b.y,b.w,b.h);
    const lbl=`#${{i+1}} ${{NAMES[b.cls]||b.cls}}`;ctx.font='bold 12px monospace';
    const tw=ctx.measureText(lbl).width+10;ctx.fillStyle=c;ctx.fillRect(b.x,Math.max(b.y-20,0),tw,20);
    ctx.fillStyle='#000';ctx.fillText(lbl,b.x+5,Math.max(b.y-5,14));
  }});
  if(cur){{ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.setLineDash([5,3]);ctx.strokeRect(cur.x,cur.y,cur.w,cur.h);ctx.setLineDash([]);}}
}}
function pos(e){{const r=C.getBoundingClientRect();return{{x:e.clientX-r.left,y:e.clientY-r.top}};}}
C.onmousedown=e=>{{if(e.button===2)return;const p=pos(e);drag=true;sx=p.x;sy=p.y;}};
C.onmousemove=e=>{{if(!drag)return;const p=pos(e);cur={{x:Math.min(sx,p.x),y:Math.min(sy,p.y),w:Math.abs(p.x-sx),h:Math.abs(p.y-sy)}};draw();}};
C.onmouseup=e=>{{if(!drag)return;drag=false;if(cur&&cur.w>5&&cur.h>5){{boxes.push({{...cur,cls:0}});refresh();}}cur=null;draw();}};
C.oncontextmenu=e=>{{e.preventDefault();const p=pos(e);boxes=boxes.filter(b=>!(p.x>=b.x&&p.x<=b.x+b.w&&p.y>=b.y&&p.y<=b.y+b.h));refresh();draw();}};
function setcls(i,v){{boxes[i].cls=parseInt(v);draw();updateJson();}}
function del(i){{boxes.splice(i,1);refresh();draw();}}
function updateJson(){{
  const out=boxes.map(b=>{{return{{cls:b.cls,x1:Math.round(b.x/SCALE),y1:Math.round(b.y/SCALE),x2:Math.round((b.x+b.w)/SCALE),y2:Math.round((b.y+b.h)/SCALE)}};}} );
  document.getElementById('json-out').textContent=JSON.stringify(out);
}}
function refresh(){{
  const l=document.getElementById('list');
  if(!boxes.length){{l.innerHTML='<span style="color:#555">No boxes</span>';updateJson();return;}}
  l.innerHTML=boxes.map((b,i)=>{{
    const c=CLRS[b.cls]||'#555';
    const opts=NAMES.map((n,idx)=>`<option value="${{idx}}" ${{b.cls===idx?'selected':''}}>${{n}}</option>`).join('');
    return `<div class="row" style="border-left-color:${{c}}">
      <span>#${{i+1}} (${{Math.round(b.x/SCALE)}},${{Math.round(b.y/SCALE)}})→(${{Math.round((b.x+b.w)/SCALE)}},${{Math.round((b.y+b.h)/SCALE)}})</span>
      <select onchange="setcls(${{i}},this.value)">${{opts}}</select>
      <button onclick="del(${{i}})">✕</button></div>`;
  }}).join('');
  updateJson();
}}
</script></body></html>"""

    return html, dh
