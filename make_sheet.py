from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.units import mm
from vision.board import SIZE, ANCHORS, CHECKS, DICT, cv2
w,h=SIZE
c=Canvas('MedBox-Letter-v1.pdf',pagesize=(w*mm,h*mm))
c.setTitle('MedBox | Letter calibration sheet v1')
c.scale(mm,mm)
def label(x,y,s,size=10,bold=False):
 c.setFont('Helvetica-Bold' if bold else 'Helvetica',size/mm)
 c.drawCentredString(x,h-y,s)
def marker(i,x,y,side):
 grid=cv2.aruco.generateImageMarker(DICT,i,6)
 for j,row in enumerate(grid):
  for k,v in enumerate(row):
   if not v:c.rect(x+k*side/6,h-y-(j+1)*side/6,side/6,side/6,fill=1,stroke=0)
for i,(x,y) in enumerate(ANCHORS):marker(i,x,y,36)
for i,(x,y) in enumerate(CHECKS):
 marker(i+4,x-15,y-15,30)
 label(109,y+2,'ABC'[i],18,True)
 label(181,y+1,f'Y = {y} mm',11,True)
label(140,19,'MEDBOX    /    CAMERA CALIBRATION    +    LETTER V1',12,True)
label(140,26,'Print at 100% on US Letter in landscape. Keep the sheet flat.',10)
c.setLineWidth(.45)
c.line(90,h-194,190,h-194)
for i in range(11):
 x=90+10*i
 c.line(x,h-194,x,h-194+(3 if i%5==0 else 1.5))
label(140,200,'100 mm   /   Measure between the outer ticks',9,True)
c.line(32,h-58,32,h-158)
for i in range(11):
 y=h-58-i*10
 c.line(32,y,32+(3 if i%5==0 else 1.5),y)
label(50,109,"100 mm",9,True)
c.save()
