// SPDX-License-Identifier: MIT
// Run from the repository root. Uses the actual pinned game logic.
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
const episodes = Number(process.argv[2] || 300);
const out = process.argv[3] || 'data';
const sources = JSON.parse(fs.readFileSync('sources.json', 'utf8'));
const commit = execFileSync('git', ['-C', 'vendor/spot-snake', 'rev-parse', 'HEAD'], {encoding:'utf8'}).trim();
if (commit !== sources.spot_snake) throw Error('Game revision differs from sources.json');
const html = fs.readFileSync('vendor/spot-snake/index.html', 'utf8');
const src = html.slice(html.indexOf('/* LOGIC-START'), html.indexOf('/* LOGIC-END */'));
const L = new Function(src + ';return {createGame,step,aiQuestion,roomAfter,DIRS};')();
const rng = seed => () => (seed = seed * 16807 % 2147483647) / 2147483647;
const splits = {train:[], validation:[], test:[]}, seen = new Set();
let skipped = 0, uninformative = 0;
for (let episode = 1; episode <= episodes; episode++) {
  const rand = rng(episode), g = L.createGame(rand, 'normal');
  // Entire episodes belong to a split; duplicate observable states are removed globally.
  const split = episode % 10 === 0 ? 'test' : episode % 10 === 1 ? 'validation' : 'train';
  for (let t = 0; t < 256 && !g.over; t++) {
    const q = L.aiQuestion(g);
    if (!q.moves.length) break;
    const rooms = q.moves.map(m => L.roomAfter(g,L.DIRS[m]));
    const best = Math.max(...rooms);
    let winners = q.moves.filter((m,i) => rooms[i] === best);
    const straight = winners.find(m => L.DIRS[m].x===g.dir.x && L.DIRS[m].y===g.dir.y);
    if (straight) winners=[straight];
    if (q.moves.length > 1 && winners.length === q.moves.length) uninformative++;
    if (q.moves.length > 1 && winners.length < q.moves.length) {
      const canonical = JSON.stringify([q.state, [...q.options].sort()]);
      const hash = createHash('sha256').update(canonical).digest('hex');
      if (!seen.has(hash)) {
        seen.add(hash);
        const order = q.moves.map((_,i)=>i);
        for (let i=order.length-1;i>0;i--) { const j=Math.floor(rand()*(i+1)); [order[i],order[j]]=[order[j],order[i]]; }
        splits[split].push({id:hash,episode,step:t,state:q.state,ask:q.ask,
          moves:order.map(i=>q.moves[i]),options:order.map(i=>q.options[i]),winners});
      } else skipped++;
    }
    // 20% exploration among already-filtered safe moves.
    const pool = rand()<0.2 ? q.moves : winners;
    g.dir = L.DIRS[pool[Math.floor(rand()*pool.length)]];
    if (L.step(g,rand)==='over') throw Error('The game offered a fatal move');
  }
}
fs.mkdirSync(out,{recursive:true});
for(const [name,rows] of Object.entries(splits)) {
  fs.writeFileSync(`${out}/${name}.jsonl`,rows.map(r=>JSON.stringify(r)).join('\n')+'\n');
}
const stats={episodes,game_revision:commit,teacher:'max reachable room among aiQuestion candidates, then continue straight if tied; remaining ties accepted',
  skipped_all_tied:uninformative,skipped_duplicates:skipped,splits:Object.fromEntries(Object.entries(splits).map(([k,v])=>[k,v.length]))};
fs.writeFileSync(`${out}/provenance.json`,JSON.stringify(stats,null,2)+'\n');
console.log(stats);
