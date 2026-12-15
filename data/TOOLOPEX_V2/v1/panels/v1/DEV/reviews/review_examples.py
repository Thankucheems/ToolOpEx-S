from solve import *
representatives={}
for i,row in enumerate(rows):
 for kind,s in clauses(row['query']):
  representatives.setdefault(norm(s),i)
selected=samples|set(representatives.values())
if __name__=='__main__':
 print(len(selected))
 for i in sorted(set(representatives.values())-samples):
  print(i,ascii(rows[i]['query']),ascii(solve(rows[i])['arguments']))

