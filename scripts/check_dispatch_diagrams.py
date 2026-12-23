"""Check the four new diagram examples without torch."""
from math import exp, isclose
from pathlib import Path
import sys, subprocess
A=Path(__file__).resolve().parents[1]/'book/saim'
L=A/'latex_book_skeleton'
u=1/(1+exp(-1))
v=4*u
y=lambda a,b:b*v/(a+b)
assert isclose(y(.7,.3),1.2*u)
assert isclose(y(.9,.3),u)
h=1e-5
assert abs((y(.7+h,.3)-y(.7-h,.3))/(2*h)+1.2*u)<1e-9
assert abs((y(.7,.3+h)-y(.7,.3-h))/(2*h)-2.8*u)<1e-9
print('5.3  Rejected-score derivative',format(-1.2*u,'.5e'))
counts=(8,6,7,11)
assert sum(counts)==32 and sum(min(n,4) for n in counts)==16
empty, partial, full=6,4,6
d=2*empty+partial
assert d==16 and sum((empty, partial, full))==16
assert empty/16 <= .52956 <= (d-empty)/16 and 2*full+partial==16
print('5.6  Admissions by token and by expert',2*full+partial,sum(min(n,4) for n in counts))
ids=[2,3,0,3,3,0]
order=sorted(range(6),key=ids.__getitem__)
counts=[ids.count(e) for e in range(4)]
starts=[sum(counts[:e]) for e in range(4)]
ranks=[p-starts[ids[r]] for p,r in enumerate(order)]
assert counts==[2,0,1,3] and starts==[0,2,2,3]
assert order==[2,5,0,1,3,4] and ranks==[0,1,0,0,1,2]
print('6.2  Starts and ranks',starts,ranks)
x=[[n+1,1,0,-1] for n in [0,2,3,4]]
w=[[1,0,0,0],[1,0,0,-1],[0,1,0,0]]
v=[[sum(i*j for i,j in zip(row,col)) for col in w] for row in x]
assert v==[[1,2,1],[3,4,1],[4,5,1],[5,6,1]]
print('6.4  Two projected matrices',v)
for n in [5,6]:
 chapter=f'ch0{n}'
 root=A/chapter/'01_main-chapter-code'
 for key in [1,2,3,4,5,6,'experiments','exercise_solutions']:
  args=[sys.executable,*(["check_math.py",str(key)] if isinstance(key,int) else [key+'.py'])]
  record=subprocess.check_output(args,cwd=root)
  dest='check_'+str(key) if isinstance(key,int) else key
  assert record==(L/'shared/outputs'/chapter/(dest+'.log')).read_bytes(),args
 print('Eight independent transcript matches for', chapter)
