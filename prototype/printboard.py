from board import tags,a,dic
from pattern import dots
from reportlab.pdfgen.canvas import Canvas
m=72/25.4;c=Canvas('Orbit-Dot-Board.pdf',pagesize=(612,792));c.translate(306,396);c.scale(m,m);c.setFillColorRGB(0,0,0);c.setStrokeColorRGB(0,0,0)
c.setFont('Helvetica-Bold',7);c.drawString(-94,117,'ORBIT / Dot reference board / B&W')
c.setFont('Helvetica',3.6);c.drawString(-94,108,'Print at actual size. Measure both 160 mm edges. Keep board and object fixed.')
c.rect(-80,-80,160,160)
for i,t in tags.items():
 for j,row in enumerate(a.generateImageMarker(dic,i,60)[::10,::10]):
  for k,b in enumerate(row):
   if not b:c.rect(t[0,0]+k*28/6,t[0,1]-(j+1)*28/6,28/6+.01,28/6+.01,stroke=0,fill=1)
for x,y,r in dots():c.circle(float(x),float(y),float(r),stroke=0,fill=1)
c.setFont('Helvetica',3.6);c.drawString(-94,-108,'Center one opaque matte object within 60 mm. Do not cover the corner tags.')
c.rect(-50,-122,100,1,fill=1,stroke=0);c.drawCentredString(0,-128,'100 mm / US Letter / Print at 100%')
c.showPage();c.save()
