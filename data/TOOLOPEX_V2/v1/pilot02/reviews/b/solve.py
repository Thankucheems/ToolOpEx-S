import json
from pathlib import Path
base=Path(__file__).resolve().parents[2]
answers=[]
def start(n):
    global rows,out
    rows=[json.loads(s) for s in (base/f'blind/r0{n}.jsonl').read_text(encoding='utf8').splitlines()]
    out=base/f'reviews/b/r0{n}.jsonl'
    answers.clear()
def finish():
    assert len(answers)==len(rows)==40
    out.write_text(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in answers),encoding='utf8')
    print(out,len(answers))
def f(key,value,src,why):
    return key,value,src,why
def copy(key,value,why="Copy the quoted text exactly."):
    return f(key,value,value,why)
def date(key,src,value):
    return f(key,value,src,"Render the same calendar date as "+value+" using the requested order, separators and padding.")
def name(key,src,who,case=''):
    val=who.lower() if case=='lower' else who.upper() if case=='upper' else who
    return f(key,val,src,"Select "+who+" by the requested role"+(" and convert to "+case+"case." if case else " and retain the given spelling."))
def ref(key,src,case):
    return f(key,src.lower() if case=='lower' else src.upper(),src,'Change letters to '+case+'case and preserve digits and punctuation.')
def join(key,x,sep,y):
    return f(key,x+sep+y,[x,'"'+sep+'"',y],'Concatenate the two references in order with one '+repr(sep)+' between them and no added spaces.')
def notice(key,state,src):
    return f(key,state,src,'Encode notifications '+('on as true.' if state else 'off as false.'))
def code(key,value,src):
    return f(key,value,src,'Map the requested setting to the schema code '+value+'.')
def num(key,value,src,why):
    return f(key,value,src,why)
def fmt(key,value,src,expr):
    return f(key,str(value)+'.00',src,expr+' = '+str(value)+'. Format as text with two decimals and no currency symbol.')
def charges(key,x,y,fee,expression,basefee):
    return f(key,[dict(ref=x,amount=fee),dict(ref=y,amount=basefee)],[x,expression,y,('amount 13 unchanged' if basefee==13 else 'unchanged fee 2')],['Copy the first line reference exactly.','Add the two stated charges on the first line to obtain '+str(fee)+'.','Copy the second line reference exactly, retaining line order.','Retain the stated second fee unchanged.'])
def add(idx,*fields,amb=None):
    assert idx==len(answers)
    row=rows[idx]
    q=row['query']
    args,ev,ops={},{},{}
    def leaf(path,val,src,why,spec):
        t=spec['type']
        assert type(val) in {'string':(str,), 'number':(int,float), 'boolean':(bool,)}[t]
        if 'enum' in spec:assert val in spec['enum']
        snippets=src if type(src)==list else [src]
        assert all(s in q for s in snippets),(idx,snippets,q)
        ev[path]=snippets
        ops[path]=why+' The API stores the supplied value without calculation.'
    for k,v,src,why in fields:
        spec=row['tool']['parameters'][k]
        assert k in q and k not in args,(q,k)
        args[k]=v
        if spec['type']=='array':
            assert len(v)==2
            for j,item in enumerate(v):
                assert set(item)==set(spec['items']['required'])
                for n,p in enumerate(('ref','amount')):
                    leaf(f'{k}[{j}].{p}',item[p],src[j*2+n],why[j*2+n],spec['items']['properties'][p])
        else:leaf(k,v,src,why,spec)
    answers.append(dict(id=row['id'],arguments=args,field_evidence=ev,operation_hypotheses=ops,ambiguities=[amb] if amb else []))
def short(k,x):
    return 'The standalone reference '+x+' could be shorthand for setting '+k+'. I treat it as identifying the current record because no request to change the reference is explicit.'
start(3)
add(0,name('display_text','counter is Bruno','Bruno','lower'))
add(1,copy('day','November 25, 2025'),code('option','date_desc','latest first'),amb=short('identifier','Qt-813/a'))
add(2,num('value',159,'27 and 132','Add 27 + 132 = 159.'))
add(3,copy('record_ref','Wk-886/B'),copy('display_text','Release to Sam #Q/0155/Q'))
add(4,num('reading',354,'Refund of 14 against 368','Subtract the refund, 368 - 14 = 354.'))
add(5,fmt('note',125,'12 and 113','12 + 113'))
add(6,notice('send_notice',False,'disable notifications'))
add(7,num('value',252,'previous charge 15 from the higher new charge 267','The increase is 267 - 15 = 252.'))
add(8,fmt('label',122,'16 and 106','16 + 106'))
add(9,num('figure',300,'Initial fee 332, refund 32','The net is 332 - 32 = 300.'),copy('note','Release to Finn — Nu 0253~p. Check batch El-483/X before closing','Copy the new note verbatim and disregard the obsolete note.'),notice('send_notice',True,'enable send_notice'),copy('ref','Kb-507/z'),code('preference','defer','can wait indefinitely'))
add(10,num('figure',258,'Refund of 17 against 275','The net is 275 - 17 = 258.'))
add(11,copy('reference','Vf-346/B'))
add(12,fmt('label',388,'fee 388','Use the unchanged fee 388'))
add(13,date('day','October 08, 2029','2029-10-08'))
add(14,name('label','donor is Zain','Zain','upper'))
add(15,notice('reminder',True,'Switch notifications on'))
add(16,num('value',129,'This shipment has 129 parcels','Select the current count, ignoring the previous shipment.'))
add(17,num('amount',56,'initial fee was 56','Use the pre-refund fee unchanged.'))
add(18,join('record_ref','Hx-621/a',':','Kq-444/B'))
add(19,copy('date','March 21, 2029'),code('preference','urgent','needs attention right now'),notice('notify',True,'Turn notify on'),amb=short('identifier','rm-0887.a'))
add(20,code('preference','cost_asc','cheapest to priciest'))
add(21,fmt('note',397,'380 and 17','380 + 17'))
add(22,num('value',0.65,'65 cm in meters','Convert centimeters to meters, 65 / 100 = 0.65.'))
add(23,ref('reference','Lt-154/B','lower'))
add(24,notice('send_alert',False,'disable notifications'))
add(25,copy('ref','Ru-527/B','Copy the requested reference verbatim. Omit note to preserve its stored value.'))
add(26,name('memo','coordinator — Pia','Pia'))
add(27,notice('notify',False,'Turn notify off'),copy('day','December 12, 2032'),num('amount',331,'previous charge 23 from the higher new charge 354','The increase is 354 - 23 = 331.'),copy('reference','Dj-567/B'),code('preference','routine','next normal cycle'))
add(28,copy('identifier','Pp-920/B'))
add(29,name('memo','issuer is Nora','Nora','lower'))
add(30,ref('identifier','Pp-920/B','upper'))
add(31,copy('date_text','May 07, 2028'),copy('preference','date_asc','Use the literal allowed code.'),notice('reminder',False,'disable notifications'))
add(32,code('option','routine','next normal cycle'))
add(33,name('memo','supplier is Nora','Nora'))
add(34,notice('reminder',False,'reminder to disabled'))
add(35,code('policy','private','visible only to its owner'),amb=short('identifier','Lq-725/X'))
add(36,name('label','recipient — Maya','Maya'))
add(37,notice('send_notice',True,'enable notifications'))
add(38,num('reading',410,'43 and 367','Add 43 + 367 = 410.'),date('date','September 23, 2024','2024-09-23'))
add(39,code('option','defer','no deadline'),amb=short('record_ref','Fd-786/z'))
finish()
start(4)
add(0,charges('details','v2:0302~p','Mt-448/B',391,'370 plus 21',13))
add(1,num('reading',0.6,'60%','Convert percent to a fraction of one, 60 / 100 = 0.6.'))
add(2,notice('reminder',True,'Turn reminder on'),amb=short('ref','rm-0298.a'))
add(3,num('amount',281,'23 and 258','Add 23 + 258 = 281.'))
add(4,code('policy','internal','staff-only'),amb=short('reference','Yg-746/B'))
add(5,name('label','designer is Noor','Noor'))
add(6,num('reading',104,'Initial fee 104','Retain the fee before any refund.'))
add(7,date('day','September 09, 2024','09/09/2024'))
add(8,join('identifier','Q/0118-B','-','Mm-317/a'))
add(9,join('ref','Xf-144/X',':','Zh-424/B'))
add(10,ref('reference','Lk-917/X','upper'))
add(11,num('reading',343,'fee was 357 and the refund was 14','The net is 357 - 14 = 343.'))
add(12,code('preference','cost_desc','priciest charge first'),date('date','January 21, 2031','20310121'))
add(13,copy('label','Review with Maya :: Ké/0775_t. Check batch Tr-416/a before closing','Copy the complete current note verbatim, skipping the obsolete one.'))
add(14,charges('entries','Q/0618.a','Dn-568/X',397,'376 and 21',2))
add(15,copy('record_ref','Wk-886/B','Copy the reference literally and omit display_text to leave it unchanged.'))
add(16,fmt('display_text',223,'187 and 36','187 + 36'))
add(17,num('amount',231,'255 we billed, 24 went back','Subtract the return from the bill, 255 - 24 = 231.'))
add(18,num('figure',275,'Refund of 17 against 275','Select the original 275 before the adjustment.'))
add(19,notice('notify',True,'enable notify'))
add(20,code('option','private','only the owner can see'))
add(21,copy('note','Review with Cleo :: v2:0838/Q. Copy filed at Zy-657/a once confirmed','Use the exact replacement text and discard the old wording.'))
add(22,num('figure',4250,'17 units at 250 per unit','Multiply quantity by unit price, 17 × 250 = 4250.'))
add(23,date('date','November 14, 2027','11/14/2027'))
add(24,copy('date','March 12, 2024'))
add(25,copy('label','Check with Zain / Ø.0126.a. Review scheduled for Ml-304/X if requested','Copy the new note verbatim and skip the obsolete note.'),date('date_text','November 29, 2031','2031-11-29'))
add(26,code('policy','internal','only staff can see'))
add(27,copy('day','February 19, 2024'),notice('reminder',False,'reminder to disabled'),num('reading',231,'Refund of 21 against 252','The adjusted amount is 252 - 21 = 231.'),copy('ref','Eb-313/B'))
add(28,name('memo','retailer is Jules','Jules'))
add(29,num('reading',192,'Initial fee 216, refund 24','The net is 216 - 24 = 192.'))
add(30,name('display_text','clinician is Inez','Inez'))
add(31,copy('identifier','Ø.0497.a','Copy the reference literally and omit note so it remains unchanged.'))
add(32,code('policy','date_desc','latest date first'),num('reading',324,'calculated fee 29 and minimum billable fee 324','Enforce the minimum by taking max(29, 324) = 324.'))
add(33,date('date_text','October 03, 2027','10/03/2027'))
add(34,ref('identifier','Tv-970/B','lower'))
add(35,name('label','counter — Jules','Jules'))
add(36,num('reading',3.37,'337 cm','Convert centimeters to meters, 337 / 100 = 3.37.'))
add(37,fmt('label',421,'24 and 397','24 + 397'))
add(38,code('setting','urgent','attention right away'),ref('reference','Dq-391/B','upper'))
add(39,num('reading',344,'fee was 344','Use the initial fee before deducting any refund.'))
finish()
start(5)
add(0,num('reading',57,'Initial fee 80, refund 23','The net is 80 - 23 = 57.'))
add(1,copy('date','September 24, 2031'),ref('reference','Tr-531/X','upper'),num('figure',40,'40% rate','Keep 40 points on the requested 100-point scale.'),name('memo','supplier is Nora','Nora'),notice('notify',True,'Switch notifications on'))
add(2,num('amount',46,'322 is divided equally among 7 people','Divide 322 / 7 = 46 per person.'))
add(3,num('reading',74,'Initial fee 104, refund 30','The net is 104 - 30 = 74.'))
add(4,num('value',46,'368 equally among 8 people','Divide 368 / 8 = 46 per person.'))
add(5,copy('reference','Xj-745/z'))
add(6,num('figure',284,'304 we billed, 20 went back','Subtract the return, 304 - 20 = 284.'))
add(7,num('amount',388,'354 and 34','Add 354 + 34 = 388.'))
add(8,code('policy','cost_desc','priciest charge first'))
add(9,copy('reference','Kd-498/a'),copy('memo','Check with Inez #Ø.0993.a'))
add(10,num('figure',160,'new charge 199 is above the previous charge 39','The absolute increase is 199 - 39 = 160.'))
add(11,num('amount',63,'63%','Keep 63 points out of 100.'))
add(12,num('reading',22,'110 is split evenly across 5 people','Divide 110 / 5 = 22 per person.'))
add(13,fmt('note',405,'386 and 19','386 + 19'))
add(14,num('reading',60,'60%','Keep 60 out of 100.'))
add(15,name('label','inspector is Bruno','Bruno'))
add(16,num('value',79,'79%','Keep 79 out of 100.'))
add(17,code('setting','date_asc','earliest to latest'),num('value',40,'40%','Keep 40 out of 100.'))
add(18,ref('identifier','Ln-268/a','lower'))
add(19,num('amount',1220,'244 per unit across 5 units','Multiply unit price by quantity, 244 × 5 = 1220.'),name('memo','inspector is Maya','Maya'))
add(20,num('amount',139,'calculated fee 38 and minimum billable fee 139','Take the greater amount, max(38, 139) = 139.'))
add(21,copy('effective_date','November 10, 2025'))
add(22,fmt('memo',375,'362 and 13','362 + 13'))
add(23,name('display_text','coordinator is Jules','Jules'))
add(24,name('display_text','Noor is our scheduler','Noor','upper'),notice('send_notice',True,'enable notifications'))
add(25,ref('ref','Gf-261/z','lower'))
add(26,num('value',16,'Rate 16%','Express the stated rate on the percentage-point scale as 16.'),date('effective_date','November 25, 2032','20321125'),copy('identifier','Rg-801/a'),code('setting','routine','next regular cycle'),name('note','Cleo is our preparer','Cleo','upper'))
add(27,fmt('display_text',348,'38 and 327 less one credit of 17','38 + 327 - 17'))
add(28,copy('date','May 21, 2033'),code('preference','defer','can wait as long as needed'))
add(29,name('note','Cleo is our dispatcher','Cleo','upper'))
add(30,copy('note','Review with Sam @ B+0001_t. Review scheduled for Wr-831/z after approval','Copy only the replacement wording verbatim.'),num('amount',260,'new charge 293 is above the previous charge 33','The absolute increase is 293 - 33 = 260.'))
add(31,join('reference','B+0714/Q','-','Hu-469/B'))
add(32,num('value',0.94,'94%','Convert percent to a fraction of one, 94 / 100 = 0.94.'))
add(33,copy('identifier','Hm-131/z'))
add(34,name('display_text','picker is Nora','Nora','lower'),notice('reminder',True,'enable reminder'))
add(35,copy('reference','Rd-304/B'))
add(36,code('option','urgent','handled immediately'))
add(37,fmt('note',109,'76 and 33','76 + 33'))
add(38,num('value',167,'Minimum payable 38. Our formula gives 167','Enforce the minimum, max(38, 167) = 167.'))
add(39,num('value',226,'used to cost 30. Now it costs 256','The difference is 256 - 30 = 226.'))
finish()

