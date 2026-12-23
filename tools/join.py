"""join.py DIR: the last 14 title pictures melt into the first 14 of the film, and everything is numbered in one row. DIR/png holds the title, DIR/film the film."""
import cv2,glob,os,sys
o=sys.argv[1]
for j in range(14):
    a=cv2.imread(f'{o}/png/p{69+j:04d}.png').astype('f4'); b=cv2.imread(f'{o}/film/p{j:04d}.png').astype('f4'); t=(j+1)/15; t=t*t*(3-2*t)
    cv2.imwrite(f'{o}/film/p{j:04d}.png',(a*(1-t)+b*t+.5).astype('u1'),[cv2.IMWRITE_PNG_COMPRESSION,2])
for i in range(69,84):
    if os.path.exists(f'{o}/png/p{i:04d}.png'): os.remove(f'{o}/png/p{i:04d}.png')
n=len(glob.glob(f'{o}/film/p*.png')); assert n==1676,f'{n} film frames, expected 1676'
for i in range(n): os.rename(f'{o}/film/p{i:04d}.png',f'{o}/png/p{i+69:04d}.png')
print('joined',n+69,'frames')
