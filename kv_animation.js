/* KV Cache Paradox · Figure 1 (GPU dataflow) + Figure 2 (marginal costs)
   Dependency-free. Illustrative accounting units, NOT a kernel-level GPU profiler.
   Four prefixes: [The], [The cat], [The cat sat], [The cat sat on].
   Each prefix is processed to predict the NEXT token; words are not sampled in this visualization.
*/
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const root = $('kvc-circuit');
  const words = ['The', 'cat', 'sat', 'on'];
  const SVG = 'http://www.w3.org/2000/svg';
  if (root) {
    const frames = [];
    let noTotal = 0, yesTotal = 0;
    for (let n = 1; n <= 4; n++) {
      for (let unit = 0; unit < n; unit++) {
        noTotal++;
        const cacheComputes = (unit === 0);
        if (cacheComputes) yesTotal++;
        frames.push({n, unit, noTotal, yesTotal, cacheComputes});
      }
    }
    let frameIndex = 0, interval = null;
    for (let i = 0; i < frames.length; i++) $('kvc-progress').append(document.createElement('i'));

    // Draw both hardware cards with live token state, layer-wise K/V memory bank,
    // read/write wires and a current-compute/waiting indication.
    function svgBoard(withCache, frame) {
      const {n, unit, cacheComputes} = frame;
      const active = !withCache || cacheComputes;
      const id = withCache ? 'cy' : 'cn';
      const to = (type) => `url(#${id}-${type})`;
      const wire = (kind, d, visible=true) => `<path class="${kind}${visible ? '' : ' flow-silent'}" d="${d}" marker-end="${to(kind==='flow-in'?'in':kind==='flow-write'?'write':'read')}"/>`;
      const node = (x,y,w,h,title,detail,fill) => `
        <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" fill="${fill}" stroke="#aebfce"/>
        <text x="${x+w/2}" y="${y+22}" text-anchor="middle" class="board-text">${title}</text>
        <text x="${x+w/2}" y="${y+39}" text-anchor="middle" class="board-tiny">${detail}</text>`;
      const tokens = words.map((word, i) => {
        const present = i < n;
        const chosen = present && (withCache ? i===n-1 : i===unit);
        const fill = !present?'#edf1f5':chosen?(withCache?'#d7f4e9':'#ffe0e1'):'#e6eff7';
        const stroke = chosen?(withCache?'#20ad94':'#e3999f'):'#cddbe6';
        return `<g opacity="${present?1:.3}">
          <rect x="${43+i*79}" y="78" width="69" height="29" rx="7" fill="${fill}" stroke="${stroke}"/>
          <text x="${43+i*79+34.5}" y="97" class="board-text" text-anchor="middle">${word}</text>
        </g>`;
      }).join('');
      const cacheRows = withCache ? [
        {y:302,layer:1,part:'K'}, {y:326,layer:1,part:'V'},
        {y:376,layer:2,part:'K'}, {y:400,layer:2,part:'V'}
      ].map(row => {
        const label = `<text x="436" y="${row.y+12}" class="board-tiny">L${row.layer} ${row.part}</text>`;
        const slots = words.map((word,i) => {
          const exists = i<n;
          return `<rect x="${469+i*43}" y="${row.y-3}" width="38" height="19" rx="3" fill="${exists?(i===n-1&&cacheComputes?'#91dfc3':'#d9f1e8'):'#f1f4f7'}" stroke="${exists?'#8bcdc0':'#e3e9ee'}"/>
            ${exists?`<text x="${469+i*43+19}" y="${row.y+10}" class="kvc-slot-label" text-anchor="middle">${word}</text>`:''}`;
        }).join('');
        return label+slots;
      }).join('') : `<g>
        <rect x="431" y="286" width="207" height="150" rx="8" fill="#f1f4f7" stroke="#aebeca" stroke-dasharray="6 5"/>
        <text x="534" y="348" text-anchor="middle" class="kvc-empty-label">No persistent K/V</text>
        <text x="534" y="367" text-anchor="middle" class="board-small">Temporary K/V discarded</text>
        <text x="534" y="384" text-anchor="middle" class="board-small">after each forward pass</text>
      </g>`;
      const detail = withCache
        ? `one-token query · 1 × ${n} attention`
        : `full-prefix attention · ${n} × ${n} (causal)`;
      return `
        <defs>
          <pattern id="${id}-dots" width="19" height="19" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" fill="#cad9e5" opacity=".7"/></pattern>
          <marker id="${id}-in" markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto"><path d="M0 0 L6 3.5 L0 7" fill="none" stroke="#c45b63" stroke-width="1.8"/></marker>
          <marker id="${id}-read" markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto"><path d="M0 0 L6 3.5 L0 7" fill="none" stroke="#3283bc" stroke-width="1.8"/></marker>
          <marker id="${id}-write" markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto"><path d="M0 0 L6 3.5 L0 7" fill="none" stroke="#d7953c" stroke-width="1.8"/></marker>
        </defs>
        <rect x="7" y="7" width="666" height="508" rx="13" fill="#f8fbfe" stroke="#cddae6"/>
        <rect x="7" y="7" width="666" height="508" rx="13" fill="url(#${id}-dots)"/>
        <text x="25" y="35" class="board-micro">GPU ACCELERATOR · SCHEMATIC BOARD</text>
        <text x="25" y="59" class="board-head">INPUT PREFIX · ${withCache?'REUSE PAST':'FULL RECOMPUTE'}</text>
        ${tokens}
        <text x="400" y="93" class="board-small">${withCache?'Only the newest token enters':'The entire prefix enters again'}</text>
        <rect x="25" y="149" width="373" height="233" rx="15" fill="#ecf3f9" stroke="#9eb9ce" stroke-width="2"/>
        <text x="41" y="173" class="board-micro">GPU COMPUTE CHIP · TRANSFORMER ×L</text>
        ${node(42,201,132,56,'Embedding',withCache?'current token':'prefix tokens','#ffffff')}
        ${node(214,201,135,56,'Q / K / V',withCache?'new q / k / v':'all Q / K / V','#ffffff')}
        ${node(214,289,135,56,'Attention',detail,'#fffaf2')}
        ${node(42,289,132,56,'MLP + Norm','per-token features','#ffffff')}
        ${wire('flow-in','M118 108 V200',active)}
        ${wire('flow-in','M175 229 H213',active)}
        ${wire('flow-in','M282 258 V287',active)}
        ${wire('flow-in','M213 317 H174',active)}
        ${wire('flow-in','M108 346 V405',active)}
        <rect x="42" y="404" width="307" height="53" rx="9" fill="#f6f9fc" stroke="#aec5d6"/>
        <text x="195" y="427" text-anchor="middle" class="board-text">Next-token prediction</text>
        <text x="195" y="444" text-anchor="middle" class="board-tiny">read logits from final position</text>
        <rect x="413" y="149" width="244" height="313" rx="12" fill="#ecf1f8" stroke="#9eb2c8" stroke-width="2"/>
        <text x="428" y="171" class="board-micro">GPU HBM · DEVICE MEMORY</text>
        <rect x="429" y="185" width="211" height="34" rx="6" fill="#dfe7f0" stroke="#b4c4d3"/>
        <text x="534" y="207" text-anchor="middle" class="board-text">Model weights · resident</text>
        <rect x="429" y="225" width="211" height="39" rx="6" fill="#fbedde" stroke="#e4c7a5"/>
        <text x="534" y="245" text-anchor="middle" class="board-text">Temporary activations</text>
        <text x="534" y="257" text-anchor="middle" class="board-tiny">released / reused per pass</text>
        <text x="432" y="281" class="board-micro">${withCache?'PERSISTENT K/V CACHE':'PERSISTENT K/V CACHE · EMPTY'}</text>
        ${cacheRows}
        ${withCache?`<text x="535" y="447" text-anchor="middle" class="board-tiny">${n} token slot${n===1?'':'s'} × every layer</text>`:''}
        ${wire('flow-read','M429 198 H386 V211 H351',active)}
        ${withCache?wire('flow-write','M349 249 H406 V295 H428',active):''}
        ${withCache?wire('flow-read','M428 419 H405 V321 H350',active):''}
        <text x="381" y="194" text-anchor="middle" class="board-tiny">weights</text>
        ${withCache?`<text x="399" y="274" class="board-tiny" text-anchor="middle">write</text>
                     <text x="391" y="385" class="board-tiny" text-anchor="middle">read</text>`:''}
        ${withCache?`<text x="332" y="492" text-anchor="middle" class="board-text" fill="#087e70">${active?'APPEND NEW K/V · ATTEND TO ALL STORED K/V':'DONE · CACHE KEPT IN HBM · WAITING'}</text>`:
          `<text x="332" y="492" text-anchor="middle" class="board-text">RECOMPUTING TOKEN ${unit+1} OF ${n} · NO PERSISTENT CACHE</text>`}
        ${withCache&&!active?`<rect x="24" y="147" width="374" height="235" rx="14" fill="rgba(245,249,253,.28)"/>`:''}
      `;
    }

    function renderLifetime(currentN) {
      const grid = $('kvc-life-grid');
      grid.replaceChildren();
      const add = (text, cls, title='') => {
        const e = document.createElement('div');
        e.className = 'kvc-life-cell '+cls;
        e.textContent = text;
        e.title = title || text;
        grid.append(e);
      };
      add('Token','head');
      for (let i=0;i<4;i++) add('Step '+(i+1),'head');
      words.forEach((word, origin)=>{
        add(word,'token');
        for (let step=0;step<4;step++) {
          let label,kind;
          if (step<origin) {label='—';kind='future';}
          else if (step===origin) {label='WRITE';kind='compute';}
          else {label='READ';kind='read';}
          if (step===currentN-1) kind+=' active';
          add(label,kind,word+' · step '+(step+1));
        }
      });
      $('kvc-life-note').textContent=`Currently processing ${words[currentN-1]}. `+
        `K/V for ${words[0]} ${currentN===1?'is written now':`has remained in HBM since step 1 and is available to step ${currentN}`}. `+
        `All retained token K/V is stored separately for each Transformer layer.`;
    }

    function render(i) {
      const f=frames[i];
      $('kvc-stage').textContent=`Step ${f.n}/4 · process “${words.slice(0,f.n).join(' ')}”`;
      $('kvc-stage-detail').textContent=` · no-cache accounting ${f.unit+1}/${f.n}`;
      $('kvc-frame').textContent=`Frame ${i+1} / 10 · 3 s / frame`;
      [...$('kvc-progress').children].forEach((bar,k)=> bar.className=k<i?'past':k===i?'now':'');
      $('kvc-no-state').textContent=`ACTIVE ${f.unit+1}/${f.n}`;
      $('kvc-yes-state').textContent=f.cacheComputes?'CACHE WRITE + READ':'WAITING · ALREADY DONE';
      $('kvc-yes-state').classList.toggle('waiting',!f.cacheComputes);
      $('kvc-board-no').innerHTML=svgBoard(false,f);
      $('kvc-board-yes').innerHTML=svgBoard(true,f);
      $('kvc-no-frame-cost').textContent='+1 unit';
      $('kvc-no-total').textContent=`${f.noTotal} units`;
      $('kvc-no-slots').textContent='0';
      $('kvc-yes-frame-cost').textContent=f.cacheComputes?'+1 unit':'+0 units';
      $('kvc-yes-total').textContent=`${f.yesTotal} units`;
      $('kvc-yes-slots').textContent=`${f.n} / layer`;
      renderLifetime(f.n);
    }
    function stop() { if (interval!==null) {clearInterval(interval); interval=null;} }
    function play() {stop();$('kvc-toggle').textContent='Pause';$('kvc-toggle').setAttribute('aria-pressed','false');interval=setInterval(()=>{frameIndex=(frameIndex+1)%frames.length;render(frameIndex);},3000);}
    function pause() {stop();$('kvc-toggle').textContent='▶ Play';$('kvc-toggle').setAttribute('aria-pressed','true');}
    $('kvc-toggle').addEventListener('click',()=>interval===null?play():pause());
    $('kvc-restart').addEventListener('click',()=>{frameIndex=0;render(0);play();});
    render(0);
    const reduce=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if(reduce)pause();else play();
  }

  // Section 3: marginal recomputation and KV residency, preserved from v2.
  if ($('kvs-rent')) {
    const slider=$('kvs-n-slider');
    function updateRent() {
      const n=Number(slider.value);
      const saved=n*(n-1)/2;
      const residency=n*(n+1)/2;
      $('kvs-n-output').textContent=String(n);
      $('kvs-no-marginal').textContent=String(n);
      $('kvs-no-marginal-bar').style.width=(n/16*100)+'%';
      $('kvs-yes-marginal-bar').style.width=(1/16*100)+'%';
      $('kvs-saved-units').textContent=`${saved} unit${saved===1?'':'s'}`;
      $('kvs-now-slots').textContent=String(n);
      $('kvs-rent-total').textContent=String(residency);
      const bars=$('kvs-residency');
      bars.style.gridTemplateColumns=`repeat(${n},minmax(0,1fr))`;
      bars.replaceChildren();
      for (let i=1;i<=n;i++) {
        const bar=document.createElement('span');
        bar.style.height=(7+i/n*49)+'px';
        bar.title=`Step ${i}: ${i} KV slots resident per layer`;
        bars.append(bar);
      }
    }
    slider.addEventListener('input',updateRent);
    updateRent();
  }
})();