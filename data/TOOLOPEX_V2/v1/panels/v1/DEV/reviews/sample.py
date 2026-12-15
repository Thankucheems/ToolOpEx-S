from patterns import *
a,b=map(int,sys.argv[1:]); sys.stdout.reconfigure(errors='backslashreplace')
for i,r in enumerate(rows):
 if a<=i<b and i%50<5: print(i,r['tool']['name'][:1]+r['tool']['name'].split('_')[1][:1],r['query'].replace('\u2014','--'))
