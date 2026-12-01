import numpy as np
rng=np.random.default_rng(3)
N=256;M=8000
S=3
px=[rng.random(M)*N for _ in range(S)];py=[rng.random(M)*N for _ in range(S)];th=[rng.random(M)*6.283 for _ in range(S)]
T=[np.zeros((N,N)) for _ in range(S)]
SA=0.5;SD=10;TURN=0.3;STEP=1.2
def blur(A): return (A+np.roll(A,1,0)+np.roll(A,-1,0)+np.roll(A,1,1)+np.roll(A,-1,1))/5
def sense(s,a):
    x=((px[s]+SD*np.cos(th[s]+a))%N).astype(int);y=((py[s]+SD*np.sin(th[s]+a))%N).astype(int)
    return T[s][y,x]+0.9*T[(s+1)%S][y,x]-0.9*T[(s+2)%S][y,x]
k=0
for t in range(1000):
    for s in range(S):
        f=sense(s,0);l=sense(s,SA);r=sense(s,-SA)
        th[s]+=np.where((f>l)&(f>r),0,np.where((l>f)&(r>f),(rng.random(M)-.5)*2*TURN,np.where(l>r,TURN,-TURN)))
        px[s]=(px[s]+STEP*np.cos(th[s]))%N;py[s]=(py[s]+STEP*np.sin(th[s]))%N
    for s in range(S):
        T[s][py[s].astype(int),px[s].astype(int)]+=0.5
    for s in range(S): T[s]=blur(T[s])*.9
    if t%4==0:
        a=np.clip(T[0]/3,0,1)**.6;b=np.clip(T[1]/3,0,1)**.6;c=np.clip(T[2]/3,0,1)**.6
        img=np.stack([255*a+200*c,160*b+90*c,255*c+60*a+120*b],-1).clip(0,255).astype(np.uint8)
        img=np.kron(img,np.ones((2,2,1),np.uint8))
        open(f'h4/{k:04d}.ppm','wb').write(b'P6 512 512 255\n'+img.tobytes());k+=1
