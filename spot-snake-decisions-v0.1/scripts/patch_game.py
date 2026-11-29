"""SPDX-License-Identifier: MIT. Write a separate local backend version of the game."""
from pathlib import Path
p=Path('vendor/spot-snake/index.html');html=p.read_text()
start=html.index('  /* ---------- AI player: Laya picks each move ---------- */')
end=html.index('  // Asks for the next move right after a step',start)
replacement='''  /* Local Spot Snake model backend. Original collision/move filters retained. */
  var aiBtn = $('aiBtn'), ai = null, brain = null;
  function loadBrain() {
    return fetch('/health').then(function(r) {
      if (!r.ok) throw new Error('Local model server is unavailable');
      return r.json();
    });
  }
  function decide(b, q) {
    return fetch('/choose', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(q)})
      .then(function(r) { if(!r.ok) throw new Error('Model request failed'); return r.json(); })
      .then(function(r) { if(q.moves.indexOf(r.move)<0) throw new Error('Invalid model move'); return r.move; });
  }

'''
html=html[:start]+replacement+html[end:]
html=html.replace('WAKING LAYA','CONNECTING MODEL').replace('Fetching Laya...','Connecting to the local model...')
html=html.replace('src="docs/','src="/docs-assets/').replace('href="docs/','href="/docs-assets/')
Path('vendor/spot-snake/local-model.html').write_text(html)
print('Wrote vendor/spot-snake/local-model.html; serve.py will serve it at http://127.0.0.1:8000')
