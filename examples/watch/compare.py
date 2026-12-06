from PIL import Image,ImageDraw,ImageFont
import cv2,numpy as np,subprocess
from pathlib import Path
from framebreak_lab.compositor import overlay_mask,composite
from framebreak_lab.studio import frame_surface
cv2.setNumThreads(2)
out=Path(__file__).resolve().parent
asset=cv2.imread(str(out/'watch.png'),-1)
ys,xs=np.where(asset[:,:,3]>12);asset=asset[ys.min():ys.max()+1,xs.min():xs.max()+1]
w,h=432,768
y,x=np.mgrid[:h,:w];rad=np.exp(-(((x-.29*w)/(.75*w))**2+((y-.28*h)/(.55*h))**2))
bg=np.stack([38+rad*59,32+rad*54,22+rad*28],2).astype('uint8')
old=overlay_mask(w,h,'window');new,color=frame_surface(w,h,'studio')
def font(size,bold=False):return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size)
template=Image.new('RGB',(960,912),(21,26,29)); d=ImageDraw.Draw(template)
d.text((34,13),'FRAMEBREAK LAB   /   MATERIAL STUDY  01',font=font(13),fill='#a7b8b7')
for pos,t in [(34,'A   原版窗口框'),(494,'B   新版展台框')]: d.text((pos,38),t,font=font(25,True),fill='#f2efe6')
d.text((34,867),'同一镜头  ·  同一蒙版  ·  同一越框时刻',font=font(15),fill='#bfc9c9')
d.text((700,867),'CG 腕表   /   24 FPS',font=font(15),fill='#bfc9c9')
base=cv2.cvtColor(np.array(template),cv2.COLOR_RGB2BGR)
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x912','-r','24','-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'FrameBreak-AB.mp4')],stdin=subprocess.PIPE)
for i in range(144):
    t=i/24;u=np.clip((t-.45)/3.55,0,1);u=u*u*(3-2*u)
    sw=int(w*(.45+.48*u));sh=round(sw*asset.shape[0]/asset.shape[1])
    sx=round(w*(.53-.05*u)-sw/2);sy=round(h*(.46+.20*u)-sh/2)
    a=cv2.resize(asset,(sw,sh),interpolation=cv2.INTER_AREA)
    layer=np.zeros((h,w,4),np.uint8)
    ex=min(w,sx+sw);ey=min(h,sy+sh);xx=max(0,sx);yy=max(0,sy)
    layer[yy:ey,xx:ex]=a[yy-sy:ey-sy,xx-sx:ex-sx]
    alpha=layer[:,:,3];f=alpha.astype('f')[:,:,None]/255
    source=np.rint(bg*(1-f)+layer[:,:,:3]*f).astype('uint8')
    weight=np.clip((t-1.1)/.18,0,1)
    left,_=composite(source,alpha,old,weight)
    right,_=composite(source,alpha,new,weight,frame_color=color)
    canvas=base.copy();canvas[84:852,34:466]=left;canvas[84:852,494:926]=right
    p.stdin.write(canvas.tobytes())
    if i==116: cv2.imwrite(str(out/'FrameBreak-AB.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,95])
p.stdin.close();assert p.wait()==0
