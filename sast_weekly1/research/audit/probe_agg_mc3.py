import json
a=json.load(open('research/audit/probe_default_mc3.json'))
tot=sum(x['meaningful'] for x in a if x['th']!=2.0)
both=sum(x['both'] for x in a if x['th']!=2.0); fo=sum(x['fo'] for x in a if x['th']!=2.0); wo=sum(x['wo'] for x in a if x['th']!=2.0); ne=sum(x['ne'] for x in a if x['th']!=2.0)
print('tot',tot,'both',both,'fo',fo,'wo',wo,'ne',ne,'agree',(both+ne)/tot,'disc',(fo+wo)/tot,'flip%',(both+fo)/tot,'wrong%',(both+wo)/tot)
print('all incl 2deg:',sum(x['meaningful'] for x in a))
print('distinct near0:',sum(x['near0'] for x in a),sum(x['ndis'] for x in a),sum(x['near0'] for x in a)/sum(x['ndis'] for x in a))
print('diff from earlier N=400 agg: 1563 ... yes earlier was mc2')