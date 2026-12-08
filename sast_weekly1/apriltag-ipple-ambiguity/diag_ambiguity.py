import numpy as np, cv2
np.set_printoptions(precision=5, suppress=True)
K = np.array([[800.,0,320],[0,800.,240],[0,0,1]])
s=0.2
obj = np.array([[-s/2, s/2,0],[s/2,s/2,0],[s/2,-s/2,0],[-s/2,-s/2,0]])
rvec_gt = np.array([np.radians(10.),0,0]); tvec_gt=np.array([0.,0.,3.])
img,_ = cv2.projectPoints(obj, rvec_gt, tvec_gt, K, None)
img = img.reshape(-1,2)
ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, img.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
print("n solutions:", len(rvecs))
R1,_ = cv2.Rodrigues(rvecs[0]); R2,_ = cv2.Rodrigues(rvecs[1])
t1=np.ravel(tvecs[0]); t2=np.ravel(tvecs[1])
print("err:", [float(np.ravel(e)[0]) for e in errs])
print("R1:\n", R1); print("R2:\n", R2)
print("t1", t1, "t2", t2)
# relative rotation
dR = R2@R1.T
r,_ = cv2.Rodrigues(dR)
print("relative rot vector", np.ravel(r), "angle deg", np.degrees(np.linalg.norm(r)))
# relation between 3D points
X1 = (R1@obj.T).T + t1
X2 = (R2@obj.T).T + t2
print("X1 depth:", X1[:,2]); print("X2 depth:", X2[:,2])
print("X1:\n", X1); print("X2:\n", X2)
print("ratio X2/X1\n", X2/X1)
# check if X2 = X1 + something / reflection
print("norm ratio", np.linalg.norm(X2,axis=1)/np.linalg.norm(X1,axis=1))
# projections identical?
p1,_ = cv2.projectPoints(obj, rvecs[0], tvecs[0], K, None); p2,_ = cv2.projectPoints(obj, rvecs[1], tvecs[1], K, None)
print("proj diff", np.abs(p1.reshape(-1,2)-p2.reshape(-1,2)).max())
# in-plane rotation check: R1^T R2
print("R1^T R2:\n", R1.T@R2)
# angle of each solution relative to camera axes
print("cam-axis vs tag z:", R1[:,2], R2[:,2])
