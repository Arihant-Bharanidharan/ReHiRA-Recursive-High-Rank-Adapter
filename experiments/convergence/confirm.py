"""Additional paired seeds. The choice of width and X is fixed before opening test data."""
from serial import *
from screen import run as screen_run

def main():
    test=corpus('test')
    run(test,3,144,1,'dense',8)
    pairs=[(s,720,x,'dense' if x==1 else 'direct',C['confirm_steps'])
           for s in C['confirm'] for x in (1,8)]
    session('confirm',pairs,lambda *a:run(test,*a,save=a[0]==101))
    # Repeat the two most useful Phase I architecture remedies on new training seeds.
    verse=corpus('verse')
    session('repeat',[(s,m) for s in C['confirm'] for m in ('dense','direct','lr','overlap')],
            lambda *a:screen_run(verse,*a))

if __name__=='__main__': main()
