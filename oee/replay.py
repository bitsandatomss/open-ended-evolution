"""Build a portable event inspector from a saved population run."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from dataclasses import replace
from hashlib import sha256
from .population import blocks, cells
from .habitat import Habitat, advance, stock_digest, first_cycle
from .engine import Engine
from .rules import Rule
from .tessellation import square


def reconstruct(data):
    cfg = data['config']
    side = cfg['side']
    if data['protocol'] == 'patch-control-v1':
        engine = None
    else:
        rule = Rule.from_bytes(bytes.fromhex(data['rule_hex']))
        engine = Engine(replace(square(side, side), n_states=rule.n_states), rule)
    grid = np.zeros((side, side), dtype=np.uint8)
    for p in data['founders']:
        grid[cells(p, side)] = 1

    habitat = Habitat(**data['habitat']) if 'habitat' in data else None
    frames = [grid]
    stocks = [habitat.initial(grid) if habitat else None]
    for _ in range(cfg['steps']):
        frame, stock = advance(engine, frames[-1], habitat, stocks[-1])
        frames.append(frame)
        stocks.append(stock)
    if bool(habitat and habitat.patches) != (engine is None):
        raise ValueError("protocol mismatch")
    if habitat and stock_digest(stocks) != data['stock_sha256']:
        raise ValueError("resource history does not match saved run")
    if sha256(b''.join(f.tobytes() for f in frames)).hexdigest() != data['trajectory_sha256']:
        raise ValueError("trajectory does not match saved run")

    return frames, stocks, engine, habitat


def render(data):
    frames, stocks, engine, habitat = reconstruct(data)
    cfg = data['config']
    side = cfg['side']

    def pack(g):
        return base64.b64encode(g.tobytes()).decode('ascii')

    events = []
    for index in data['summary']['transmitted_events']:
        e = data['events'][index]
        arms = [frames[e['end']]]
        for pos, value in [(e['pos'], 0), (e['control'], 0), (e['pos'], 1)]:
            trial = frames[e['t']].copy()
            trial[cells(pos, side)] = value
            stock = stocks[e['t']]
            for _ in range(e['end'] - e['t']):
                trial, stock = advance(engine, trial, habitat, stock)
            arms.append(trial)
        for target in e['reversion_sensitive']:
            matches = [blocks(g).get(tuple(target)) == e['type'] for g in arms]
            if matches != [True, False, True, False]:
                raise ValueError(f"counterfactual mismatch at event {index}")
        events.append(dict(index=index, t=e['t'], end=e['end'], pos=e['pos'],
                           targets=e['reversion_sensitive'], arms=list(map(pack, arms))))
    fuel = [pack((s.astype(float)*255/(habitat.reserve*habitat.recovery)).astype(np.uint8))
            for s in stocks] if habitat else []
    payload = dict(cycle=first_cycle(frames, stocks), fuel=fuel, protocol=data['protocol'], founders=len(data['founders']), side=side, digest=data["digest"], seed=cfg['seed'], frames=list(map(pack, frames)),
                   events=events, series=data['series'])
    return HTML.replace('__DATA__', json.dumps(payload).replace('<', r'\u003c'))


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Population lab | Event replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b141c;color:#e7f0f4;font:16px/1.5 system-ui}
main{max-width:1100px;margin:auto;padding:32px 5%}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.04em;margin:6px 0}
small,label{color:#a2baca;letter-spacing:.04em}section{display:grid;grid-template-columns:1fr 1fr;gap:26px;align-items:center}
canvas{width:100%;image-rendering:pixelated;background:#101e29;display:block}
input{width:100%;accent-color:#66e4ca}select,button{font:inherit;background:#193545;color:white;border:1px solid #4c6976;padding:8px;border-radius:6px;max-width:100%}
button{cursor:pointer}b{color:#66e4ca}#arms{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
h2{margin-top:30px}p{color:#b6cbd6}#status{font-variant-numeric:tabular-nums}
@media(max-width:680px){section{grid-template-columns:1fr}#arms{grid-template-columns:1fr 1fr}}
</style><main>
<small id="meta"></small><h1>In-world transmission</h1>
<p><span id="founders"></span> identical founders share one uninterrupted world. Each pixel is a cell.
<b>Teal is state 1</b> and <span style="color:#ffb46d">amber is state 2</span>.</p>
<section><canvas id="world" aria-label="Original population"></canvas>
<div><h2 id="clock"></h2><input type="range" id="time" min="0" aria-label="Simulation step">
<button id="layer">Show resources</button> <button id="prev">Previous</button> <button id="next">Next</button>
<p id="status"></p>
<label for="event">Verified variant transmissions</label><br><select id="event"></select>
<p id="detail"></p><button id="birth">Jump to offspring</button></div></section>
<div id="checks"><h2>Same time, four conditions</h2>
<p>White outlines mark the tested offspring sites. Only the original world and remote removal retain the exact variant at these sites. The panels stay fixed to the selected event as you explore the timeline.</p>
<div id="arms"></div></div>
<p>A transmission records local dependence. It cannot establish long-term selection or open-ended evolution.</p>
</main><script>
const d=__DATA__, el=id=>document.getElementById(id), slider=el('time'), pick=el('event');
el('founders').textContent=d.founders;el('meta').textContent=d.protocol.toUpperCase()+'  /  '+d.digest+'  /  SEED '+d.seed;
if(d.cycle) el('meta').textContent+='  /  PERIOD '+d.cycle.period+' FROM STEP '+d.cycle.start;
slider.max=d.frames.length-1;
let resource=false;
el('layer').hidden=!d.fuel.length;
el('layer').onclick=()=>{resource=!resource;el('layer').textContent=resource?'Show cells':'Show resources';show(slider.value)};
function paint(c,src,marks=[],heat=false){
 const n=d.side, s=10, a=atob(src); c.width=c.height=n*s; const ctx=c.getContext('2d');
 for(let i=0;i<a.length;i++){ctx.fillStyle=heat?'hsl(191 60% '+(7+a.charCodeAt(i)/4)+'%)':['#132430','#66e4ca','#ffb46d'][a.charCodeAt(i)];ctx.fillRect(i%n*s,Math.floor(i/n)*s,s-1,s-1)}
 ctx.strokeStyle='white';ctx.lineWidth=2;
 for(const [y,x] of marks)for(const dy of [0,-n])for(const dx of [0,-n])ctx.strokeRect((x+dx)*s-3,(y+dy)*s-3,25,25)
}
function show(t){
 slider.value=t; t=+slider.value; const e=d.events[pick.selectedIndex], row=d.series[t];
 paint(el('world'),resource?d.fuel[t]:d.frames[t],!e?[]:t===e.t?[e.pos]:t===e.end?e.targets:[],resource);
 el('clock').textContent='Step '+t+' / '+slider.max;
 el('status').textContent=(resource?'Brighter sites have more fuel. ':'')+row.active+' active cells · '+Object.values(row.counts).reduce((a,b)=>a+b,0)+' isolated blocks · '+Object.keys(row.counts).length+' types'+(row.stock===undefined?'':' · '+row.stock+' resource units')
}
function choose(){
 const e=d.events[pick.selectedIndex]; if(!e){el('checks').hidden=el('birth').hidden=pick.hidden=true;el('detail').textContent='No verified variant transmissions.';show(0);return}
 show(e.t);el('detail').textContent='Parent at row '+e.pos[0]+', column '+e.pos[1]+'. Tested '+e.targets.length+' displaced offspring sites at step '+e.end+'.';
 el('arms').replaceChildren();
 e.arms.forEach((src,i)=>{const box=document.createElement('div'), c=document.createElement('canvas');
 box.textContent=['Original','Parent removed','Remote removed','Parent reverted'][i];box.append(c);el('arms').append(box);paint(c,src,e.targets)})
}
d.events.forEach(e=>pick.add(new Option('Event '+e.index+' · '+e.t+' → '+e.end)));
pick.onchange=choose;slider.oninput=()=>show(slider.value);el('prev').onclick=()=>show(+slider.value-1);el('next').onclick=()=>show(+slider.value+1);el('birth').onclick=()=>show(d.events[pick.selectedIndex].end);choose()
</script></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.run.read_text())), encoding='utf8')

