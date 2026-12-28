import numpy as np, cv2 as cv
cv.setNumThreads(2)
a=cv.aruco
dic=a.getPredefinedDictionary(a.DICT_4X4_50)
tags={}
for i,(x,y) in enumerate(( (x,y) for y in [64,21,-21,-64] for x in [-64,-21,21,64] if max(abs(x),abs(y))==64)):
    tags[i]=np.float32([[x+u,y+v,0] for u,v in [(-14,14),(14,14),(14,-14),(-14,-14)]])
if __name__=='__main__':
    import trimesh as tm
    from shapely.geometry import Polygon
    from reportlab.pdfgen.canvas import Canvas
    m=72/25.4
    c=Canvas('Orbit.pdf',pagesize=(612,792))
    def start(title,sub):
        c.translate(306,396)
        c.scale(m,m)
        c.setFillColorRGB(.04,.2,.27)
        c.setFont('Helvetica-Bold',7)
        c.drawString(-94,117,title)
        c.setFont('Helvetica',3.6)
        c.drawString(-94,108,sub)
        c.setFillColorRGB(0,0,0)
        c.setLineWidth(.25)
    def end(note):
        c.drawString(-94,-108,note)
        c.rect(-50,-122,100,1,fill=1,stroke=0)
        c.drawCentredString(0,-128,'100 mm   /   US Letter   /   Print at 100%')
        c.showPage()
    start('01    /    Orbit     +     Lens stations','Extend each ray to 300 mm with a tape. Mark the table, then swap in page 2 with the same orientation.')
    for i in range(12):
        c.line(0,0,0,84)
        c.drawCentredString(0,88,str(i+1))
        c.rotate(-30)
    c.setFillColorRGB(1,1,1)
    c.circle(0,0,34,fill=1)
    c.setFillColorRGB(0,0,0)
    c.drawCentredString(0,14,'A    /    20 degrees, all 12')
    c.drawCentredString(0,7,'B    /    40 degrees, odd')
    c.drawCentredString(0,-10,'C    /    60 degrees, even')
    c.drawCentredString(0,-17,'D    /    5 degrees, optional')
    c.drawCentredString(0,-1,'+')
    end('Use stable platforms. For a 25 mm target midpoint, lens heights A 134, B 277, C 545, D 51 mm.')
    start('02    /    Orbit     +     Camera board','Check both 160 mm edges with a separate ruler. Mount flat on rigid white card. Station 1 is at the top.')
    c.rect(-80,-80,160,160)
    for i,t in tags.items():
        for j,row in enumerate(a.generateImageMarker(dic,i,60)[::10,::10]):
            for k,b in enumerate(row):
                if not b:c.rect(t[0,0]+k*28/6,t[0,1]-(j+1)*28/6,28/6+.01,28/6+.01,stroke=0,fill=1)
    c.drawCentredString(0,-1,'+')
    end('Center one matte object within a 60 mm diameter. Keep this sheet still. Avoid curled edges and shadows.')
    start('03    /    Orbit     +     Dock registration','Place this on the platform after locating the rear lens above its station. Tape the dock down securely.')
    c.rect(-26,-42.5,52,85)
    c.drawCentredString(0,48,'TALL END   /   OBJECT')
    c.drawCentredString(0,0,'52 x 85 mm')
    end('Move the platform to compensate for lens offset after every change of dock. Keep the lens clear.')
    c.save()
    for angle in [5,20,40,60]:
        # cross section in horizontal depth and height, rear camera faces positive depth
        s,h=np.sin(np.radians(angle)),np.cos(np.radians(angle))
        def p(u,v):return (26+u*h+v*s,23-u*s+v*h)
        poly=Polygon([(0,0),(85,0),(85,4),p(20,36),p(16,36),p(16,0),p(0,0),p(0,8),p(-4,8),(0,4)])
        assert poly.is_valid
        obj=tm.creation.extrude_polygon(poly,52)
        obj.export(f'Dock{angle}.stl')
    for width in [2,4,6,8]:
        tm.creation.box([width,7,45]).export(f'Shim{width}.stl')
