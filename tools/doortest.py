import cv2, glob, numpy as np, sys
ROI = (0.245, 0.24, 0.785, 0.79)   # door opening, fractions x1,y1,x2,y2
def feat(img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(ROI[0]*w), int(ROI[1]*h), int(ROI[2]*w), int(ROI[3]*h)
    g = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (160, 90), interpolation=cv2.INTER_AREA)
    g = cv2.equalizeHist(g)
    e = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)   # horizontal panel edges
    e = np.abs(e); e = (e - e.mean()) / (e.std() + 1e-6)
    rows = e.mean(axis=1)                          # row profile: closed door = regular stripes
    return e.ravel(), (rows - rows.mean()) / (rows.std() + 1e-6)
fs = {f.split('/')[-1]: feat(cv2.imread(f)) for f in sorted(glob.glob(sys.argv[1] + '/*.jpg'))}
names = list(fs)
print('pairwise NCC (edge map) / row-profile corr')
for a in names:
    print(a[:26].ljust(27), ' '.join('%5.2f/%5.2f' % (float(np.dot(fs[a][0], fs[b][0]) / len(fs[a][0])), float(np.dot(fs[a][1], fs[b][1]) / len(fs[a][1]))) for b in names))
