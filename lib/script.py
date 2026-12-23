"""Words on screen, credits and the grade of each shot."""
import os,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
TINT=[(1.10,1.,.96),(1.05,.99,.90),(1.05,.99,.90),(1.04,.99,.92),(1.06,.98,.87),(1.05,.985,.89)]; EV=[.55,-1.12,-1.12,-1.30,-1.52,-1.42]; SAT=[1.20,1.24,1.22,1.12,1.26,1.20]; GLARE=[1.,1.,1.,.8,1.,1.]; ROLL=[1.,.67,.67,.64,.59,.63]
WARM=[(.0,.0,.0),(.018,.0,-.026),(.018,.0,-.026),(.012,.0,-.014),(.020,.0,-.030),(.016,.0,-.022)]; COOL=[(-.004,.0,.010),(-.008,-.001,.010),(-.008,-.001,.010),(-.004,.0,.005),(-.012,-.003,.010),(-.008,-.001,.008)]
CREAM=(244,241,234); INK=(38,51,65)
OPEN=[(.12,3.0,[("One person with an idea.",'playfair',80,600,.12),("One AI meetup in Auckland.",'playfair',80,600,.75),("17 December 2025",'inter',52,600,.95)]),(3.25,4.95,[("The next morning,",'playfair',84,600,3.25),("one WhatsApp group.",'playfair',84,600,3.45)])]     # film time
TEXT=[(15.0,17.3,["Then others joined in."],.745),(18.6,21.4,["Sharing ideas."],.17),(29.65,32.5,["Making friends."],.17),(37.35,39.4,["Building businesses."],.105),(39.85,44.4,["Since then, more than","1,000 people have joined."],.17)]     # source time
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def eo(x): x=np.clip(x,0,1); return 1-(1-x)**4
_c={}
def font(kind,px,wt):
    k=(kind,px,wt)
    if k not in _c: f=ImageFont.truetype(R+f'/build/fonts/{kind}.ttf',px); f.set_variation_by_axes([wt] if kind=='playfair' else [min(32,max(14,px*.75)),wt]); _c[k]=f
    return _c[k]
def over(x,im,a,shadow=.7,even=False):
    """cream type with a soft dark breath behind it, so it reads on any sky"""
    import cv2; m=np.asarray(im,'f4')/255.; al=m[...,3:]*a; 
    if al.max()<=0: return x
    top=float(m[...,3].max()) if even else 1.; w=x.shape[1]; s=(cv2.GaussianBlur(m[...,3],(0,0),w/90)[...,None]*1.6+cv2.GaussianBlur(m[...,3],(0,0),w/300)[...,None]*.5)/top; x=x*(1-np.clip(s,0,1)*shadow*a*top); return x*(1-al)+m[...,:3]*al      # even: the shade goes at the same pace as the type
def line_img(w,h,items):
    im=Image.new('RGBA',(w,h),CREAM+(0,)); d=ImageDraw.Draw(im)
    for txt,f,cx,cy,op,col in items: d.text((cx,cy),txt,font=f,fill=col+(int(255*op),),anchor='mm',features=['lnum'])
    return im
def fit(L,px,mx):
    """largest size up to px whose longest line stays inside a 4:5 crop"""
    m=max(font('playfair',px,600).getlength(s,features=['lnum']) for s in L); return px if m<=mx else int(px*mx/m)
def logo(w,px,op):
    k=('logo',px)
    if k not in _c:
        a=np.asarray(Image.open(R+'/brand/logo.png').convert('RGBA'),'f4').copy(); rgb=a[...,:3]; blue=(rgb[...,2]>200)&(rgb[...,0]<120); white=(rgb.min(-1)>200); keep=np.zeros(a.shape[:2],bool); keep[:,515:]=True; _c[k]=Image.fromarray(a.astype('u1')).resize((px,int(px*203/600)),Image.LANCZOS)
    im=_c[k]
    if op<1: q=np.asarray(im).copy(); q[...,3]=(q[...,3]*op).astype('u1'); im=Image.fromarray(q)
    return im
def dark(x,w,h,top,a):
    """a shaded lower third"""
    if a<=0: return x
    y=(np.arange(h,dtype='f4')/h)[:,None,None]; return x*(1-a*ss(top,1.,y))
def type_on(x,t,w,h,to):
    """t: source time (tied to the picture). to: film time (tied to the viewer)"""
    import cv2; k=w/1920.
    for a,b,L in OPEN:
        if not a-.1<to<b+.4: continue
        it=[]; y=.655; out=1-ss(b,b+.30,to)
        for s_,fk,px,wt,t0 in L: p=int(px*k); p=fit([s_],p,820*k) if fk=='playfair' else p; e=eo((to-t0)/.38); it.append((s_,font(fk,p,wt),w/2,h*y+(1-e)*8*k,float(e*out),CREAM)); y+=.092
        x=over(dark(x,w,h,.45,.30*out),line_img(w,h,it),1.)
    for a,b,L,y0 in TEXT:
        if not a-.1<t<b+.5: continue
        n=len(L); px=fit(L,int((92 if n==1 else 78)*k),820*k); f=font('playfair',px,600); out=1-ss(b,b+.4,t); it=[]; cx=w*.5; wn=0
        for j_,s_ in enumerate(L):
            ws=s_.split(' '); X=cx-f.getlength(s_,features=['lnum'])/2
            for i_,wd in enumerate(ws): e=eo((t-a-.07*wn)/.65); wn+=1; pre=f.getlength(' '.join(ws[:i_])+(' ' if i_ else ''),features=['lnum']); it.append((wd,f,X+pre+f.getlength(wd,features=['lnum'])/2,h*y0+(j_-(n-1)/2)*px*1.26+(1-e)*14*k,float(e*out),INK))
        m=np.asarray(line_img(w,h,it),'f4')/255.; al=m[...,3:]; col=np.array(INK,'f4')/255.; hz=np.clip(cv2.GaussianBlur(m[...,3],(0,0),w/40)*2.4,0,1)[...,None]*.30; x=x*(1-hz)+hz*np.array([.95,.93,.90],'f4'); x=x*(1-al)+col*al
    if 45.3<t<49.3: x=big(x,["Merry Christmas,","everyone."],t,45.42,48.75,w,h,.225,INK)
    return x
def big(x,L,t,a,b,w,h,yc,col,px=116,haze=(.975,.945,.90)):
    """the two greetings: same type, same size, one by day and one by night"""
    import cv2; k=w/1920.; f=font('playfair',int(px*k),700); day=col==INK; g,d=(.2,.6) if day else (.04,.18); out=1-ss(b,b+(.35 if day else .12),t); n=len(L); m=np.asarray(line_img(w,h,[(s_,f,w/2,h*(yc+(.135 if col==INK else .110)*(j-(n-1)/2))+(1-eo((t-a-g*j)/d))*14*k,float(eo((t-a-g*j)/d)*out),col) for j,s_ in enumerate(L)]),'f4')/255.; al=m[...,3:]
    if col==INK: hz=np.clip(cv2.GaussianBlur(m[...,3],(0,0),w/50)*2.2,0,1)[...,None]*.40; x=x*(1-hz)+hz*np.array(haze,'f4')
    else: top=max(float(m[...,3].max()),1e-3); s=(cv2.GaussianBlur(m[...,3],(0,0),w/80)[...,None]*1.6+cv2.GaussianBlur(m[...,3],(0,0),w/300)[...,None]*.5)/top; x=x*(1-np.clip(s,0,1)*.62*top)
    return x*(1-al)+m[...,:3]*al
# ------------------------------------------------------------------ the new ending: one line to a burst, on the dark sand under the sky
NIGHT=[(55.12,57.82,.10,["In 2027, we’ll help","New Zealand."]),(57.94,60.24,.10,["Sharing our skills."]),(60.36,63.36,.28,["Helping people find","their way."])]      # in, gone, how long it takes to go: whole for 2.5, 2.1 and 2.6 s, a clear beat between them
CARD=64.50; FADE=(73.20,73.7)
def type_end(x,t,w,h):
    import cv2; k=w/1920.
    if 52.5<t<63.8: x=dark(x,w,h,.60,.58*float(ss(52.55,53.0,t)*(1-ss(63.05,63.75,t))))      # one shade under all four lines, so it does not pump between them
    if 52.6<t<55.2: x=big(x,["And a happy","New Year."],t,52.77,54.98,w,h,.866,CREAM)
    for a,b,o_,L in NIGHT:
        if not a-.1<t<b+.4: continue
        n=len(L); px=fit(L,int(83*k),820*k); f=font('playfair',px,600); out=1-ss(b-o_,b,t); it=[]; wn=0
        for j,s_ in enumerate(L):
            ws=s_.split(' '); X=w/2-f.getlength(s_,features=['lnum'])/2
            for i,wd in enumerate(ws): e=eo((t-a)/.18); wn+=1; pre=f.getlength(' '.join(ws[:i])+(' ' if i else ''),features=['lnum']); it.append((wd,f,X+pre+f.getlength(wd,features=['lnum'])/2,h*(.866 if n>1 else .872)+(j-(n-1)/2)*px*1.15+(1-e)*12*k,float(e*out),CREAM))
        x=over(x,line_img(w,h,it),1.,even=True)
    if t>CARD-.35:                                        # everything in by CARD+.65, then 8 s before the fade
        q=float(ss(CARD-.35,CARD+.35,t)); Y,X=np.mgrid[0:h,0:w].astype('f4'); yy=(Y/h)[...,None]; r=np.hypot((X-w/2)/(w*.250),(Y-h*.335)/(h*.285))[...,None]; foot=.60*ss(.70,.83,yy)*(1-.72*ss(.345,.46,np.abs(X/w-.5)))[...,None]; z=near_credits(w,h); b=cv2.GaussianBlur(cv2.morphologyEx(np.ascontiguousarray(x,dtype='f4'),cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(int(34*k)|1,)*2)),(0,0),6*k); x=x+(np.minimum(x,b*1.04+.008)-x)*q*z; lamp=ss(.42,.80,x.max(-1,keepdims=True)); x=x*(1-q*(.02+.56*np.exp(-r**4*.8)+foot).clip(0,.72)*(1-.62*lamp))      # shade only where there are words, and lamps and sparks stay the brightest things in it; no lamp behind the credits, where it read as an accent on a letter
        im=Image.new('RGBA',(w,h),CREAM+(0,)); e=eo((t-CARD)/.4); g=logo_light(int(560*k),float(np.clip(e,0,1))); im.alpha_composite(g,(int(w/2-g.width/2),int(h*.112+(1-e)*14*k))); x=over(x,im,1.,.55)
        it=[(s_,f,w/2,h*y+(1-eo((t-t0)/.4))*10*k,float(max(0,eo((t-t0)/.4))),CREAM) for s_,f,y,t0 in (("Join us. It’s free.",font('inter',int(70*k),600),.386,CARD+.08),("thecolab.ai/join",font('inter',int(106*k),800),.488,CARD+.14))]; x=over(x,line_img(w,h,it),1.,.85)
        px=int(48*k)
        e=float(np.clip(eo((t-CARD-.25)/.4),0,1)); f=font('inter',px,500); x=over(x,line_img(w,h,[(s_,f,w/2,h*(.800+.0585*j),e*.74,CREAM) for j,s_ in enumerate(CREDIT)]),1.,.7)
    return x
def near_credits(w,h):                                    # 1 on and close around the credit letters, 0 elsewhere
    import cv2; q=('credz',w)
    if q not in _c: k=w/1920.; m=np.asarray(line_img(w,h,[(s_,font('inter',int(48*k),500),w/2,h*(.800+.0585*j),1.,CREAM) for j,s_ in enumerate(CREDIT)]),'f4')[...,3]/255.; _c[q]=np.clip(cv2.GaussianBlur(m,(0,0),16*k)*8,0,1)[...,None]
    return _c[q]
def logo_light(px,op):
    k=('logol',px)
    if k not in _c: _c[k]=Image.open(R+'/brand/logo-light.png').convert('RGBA').resize((px,int(px*203/600)),Image.LANCZOS)
    q=np.asarray(_c[k]).copy(); q[...,3]=(q[...,3]*op).astype('u1'); return Image.fromarray(q)
CREDIT=["Whangamatā, Coromandel","Bird recordings: Department of Conservation (NZ), CC BY 4.0","Terrain, imagery: LINZ, Waikato Regional Council, CC BY 4.0"]
