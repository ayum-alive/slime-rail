import numpy as np
rng=np.random.default_rng(7)
N=256;M=20000
px=rng.random(M)*N;py=rng.random(M)*N;th=rng.random(M)*6.283
T=np.zeros((N,N));F=np.zeros((N,N))
yy,xx=np.mgrid[0:N,0:N]
pts=[(rng.random()*200+28,rng.random()*200+28) for _ in range(14)]
for (a,b) in pts: F+=np.exp(-((xx-a)**2+(yy-b)**2)/(2*4**2))
SA=0.5;SD=10;TURN=0.3;STEP=1.2
def sense(a):
    x=((px+SD*np.cos(th+a))%N).astype(int);y=((py+SD*np.sin(th+a))%N).astype(int);return T[y,x]
def blur(T):
    return (T+np.roll(T,1,0)+np.roll(T,-1,0)+np.roll(T,1,1)+np.roll(T,-1,1))/5
k=0
for t in range(1200):
    f=sense(0);l=sense(SA);r=sense(-SA)
    th+=np.where((f>l)&(f>r),0,np.where((l>f)&(r>f),(rng.random(M)-.5)*2*TURN,np.where(l>r,TURN,-TURN)))
    px=(px+STEP*np.cos(th))%N;py=(py+STEP*np.sin(th))%N
    T[py.astype(int),px.astype(int)]+=0.5
    T+=0.8*F
    T=blur(T)*.9
    if t%4==0:
        v=np.clip(T/ 3,0,1)**.5
        img=np.stack([255*v,200*v**1.5,60+120*v**2],-1).astype(np.uint8)
        img=np.kron(img,np.ones((2,2,1),np.uint8))
        open(f'n/{k:04d}.ppm','wb').write(b'P6 512 512 255\n'+img.tobytes());k+=1
