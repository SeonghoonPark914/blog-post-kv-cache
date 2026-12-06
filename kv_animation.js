/* Figure 1: token-by-token GPU dataflow; schematic, not benchmark-generated tokens. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const root = $('kvc-circuit');
  if(root) {
    const tokens = ['The','cat','sat','on','the'];
    const steps = [{word:'sat',prefix:tokens.slice(0,3),next:'on',phase:'Prefill',stage:'Prompt prefill'}];
    for(const [word,idx,next] of [['on',3,'the'],['the',4,'mat']].map(x=>x)){
      for(const [phase,stage] of [['Input','Input token'],['QKV','Build Q / K / V'],['Memory','Read + write cache'],['Attention','Attend over context'],['Output','Predict next token']]){
        steps.push({word,prefix:tokens.slice(0,idx+1),next,phase,stage});
      }
    }
    let current=0,interval=null;
    const NS='http://www.w3.org/2000/svg';
    const node=(tag,attrs,body)=>{
      const e=document.createElementNS(NS,tag);
      for(const [k,v] of Object.entries(attrs||{}))e.setAttribute(k,String(v));
      if(body!==undefined)e.textContent=String(body);
      return e;
    };
    const add=(p,tag,attrs,body)=>{const e=node(tag,attrs,body);p.append(e);return e;};
    const path=(p,d,cls,marker)=>add(p,'path',{d,class:cls,'marker-end':'url(#'+marker+')'});
    function wordRow(id,words,cache){
      const row=$(id);row.replaceChildren();
      const ws=cache&&current!==0?[words[words.length-1]]:words;
      ws.forEach((w,i)=>{
        const el=document.createElement('span');
        el.className='kvf-token'+(i===ws.length-1?' new':'');
        el.textContent=w;
        row.append(el);
      });
    }
    function draw(id,step,cache){
      const svg=$(id);svg.replaceChildren();
      const defs=add(svg,'defs',{});
      const markers=[['normal','#8a9eae'],['read','#3186b6'],['write','#098b7c']];
      for(const [name,color] of markers){
        const marker=add(defs,'marker',{id:id+'-'+name,markerWidth:7,markerHeight:7,refX:6,refY:3.5,orient:'auto'});
        add(marker,'path',{d:'M0 0 L7 3.5 L0 7',stroke:color,fill:'none','stroke-width':1.5});
      }
      const phase=current===0?'Prefill':step.phase;
      const active=name=>phase===name||phase==='Prefill';
      const boxes=[
        {name:'Embedding',x:18,w:100,sub:cache&&current>0?step.word:'prefix'},
        {name:'QKV',x:148,w:100,sub:cache?'new Q / K / V':'full Q / K / V'},
        {name:'Attention',x:278,w:105,sub:cache?'cached + new':'recomputed K/V'},
        {name:'Logits',x:414,w:90,sub:'→ '+step.next}
      ];
      const highlighted=phase==='Input'?0:phase==='QKV'||phase==='Memory'?1:phase==='Attention'?2:phase==='Output'?3:-1;
      add(svg,'text',{x:18,y:21,class:'kvf-svg-heading'},cache?'ONE NEW TOKEN + HBM':'RECOMPUTE FULL PREFIX');
      for(const [i,box] of boxes.entries()){
        const shade=i===highlighted||phase==='Prefill'?cache?'#ddf5eb':'#f8e9e7':'#f4f8fa';
        add(svg,'rect',{x:box.x,y:49,width:box.w,height:60,rx:9,class:'kvf-svg-box',fill:shade});
        add(svg,'text',{x:box.x+box.w/2,y:72,'text-anchor':'middle',class:'kvf-svg-title'},box.name);
        add(svg,'text',{x:box.x+box.w/2,y:90,'text-anchor':'middle',class:'kvf-svg-small'},box.sub);
      }
      const links=[['M118 79 H147','Input'],['M248 79 H277','QKV'],['M383 79 H413','Attention']];
      for(const [d,segment] of links){
        path(svg,d,'kvf-svg-wire'+((active(segment)||phase==='Memory'&&segment==='QKV')?' active':''),id+'-normal');
      }
      add(svg,'text',{x:18,y:134,class:'kvf-svg-small'},'Current token: '+step.word+'  ·  predicted next token: '+step.next+' (illustrative)');
      if(cache) {
        add(svg,'rect',{x:18,y:149,width:486,height:121,rx:10,class:'kvf-hbm-zone'});
        add(svg,'text',{x:31,y:168,class:'kvf-svg-heading'},'GPU HBM · PERSISTENT K/V (PER LAYER)');
        const prev=step.prefix.slice(0,-1);
        let xx=31;
        for(const [i,word] of step.prefix.entries()){
          const boxCurrent=i===step.prefix.length-1;
          const visible=!boxCurrent||phase==='Memory'||phase==='Attention'||phase==='Output'||phase==='Prefill';
          if(!visible)continue;
          add(svg,'rect',{x:xx,y:178,width:Math.min(89,440/step.prefix.length),height:26,rx:5,fill:boxCurrent?'#c4eadc':'#e2f0f7',stroke:boxCurrent?'#8ac8b3':'#bfd5e1'});
          add(svg,'text',{x:xx+Math.min(89,440/step.prefix.length)/2,y:195,'text-anchor':'middle',class:'kvf-svg-slot'},'K/V('+word+')');
          xx+=Math.min(89,440/step.prefix.length)+6;
        }
        const writing=phase==='Memory'||phase==='Prefill';
        const reading=phase==='Attention'||phase==='Memory'||phase==='Prefill';
        path(svg,'M200 109 V142 H123 V149','kvf-svg-wire kvf-write'+(writing?' active':''),id+'-write');
        path(svg,'M371 149 V129 H330 V109','kvf-svg-wire kvf-read'+(reading?' active':''),id+'-read');
        add(svg,'text',{x:27,y:229,class:'kvf-svg-small'},'WRITE  K/V('+step.word+')  → HBM');
        add(svg,'text',{x:270,y:229,class:'kvf-svg-small'},'READ  '+prev.length+' earlier position'+(prev.length===1?'':'s'));
        add(svg,'text',{x:27,y:254,class:'kvf-svg-small'},'Q('+step.word+') attends to past K/V + current K/V');
      } else {
        add(svg,'rect',{x:18,y:149,width:486,height:121,rx:10,class:'kvf-empty-zone'});
        add(svg,'text',{x:31,y:175,class:'kvf-svg-heading'},'GPU HBM · NO PERSISTENT K/V');
        add(svg,'text',{x:31,y:203,class:'kvf-svg-note'},'The decoder reprojects: '+step.prefix.join(' · '));
        add(svg,'text',{x:31,y:229,class:'kvf-svg-small'},'Q('+step.word+') attends to recomputed K/V for all '+step.prefix.length+' positions');
        add(svg,'text',{x:31,y:255,class:'kvf-svg-small'},'Temporary K/V can be discarded after this forward');
      }
    }
    function render(){
      const s=steps[current];
      const prior=current===0?3:current<=5?3:4;
      const n=s.prefix.length;
      $('kvf-stage').textContent=s.stage+' · '+s.word;
      $('kvf-count').textContent=(current+1)+' / '+steps.length;
      wordRow('kvf-no-tokens',s.prefix,false);
      wordRow('kvf-yes-tokens',s.prefix,true);
      draw('kvf-pipe-no',s,false);
      draw('kvf-pipe-yes',s,true);
      $('kvf-no-work').textContent=String(n);
      $('kvf-yes-work').textContent=current===0?'3':'1';
      const uncached=current===0?3:current<=5?7:12;
      const cached=current===0?3:current<=5?4:5;
      $('kvf-no-total').textContent=uncached+' units';
      $('kvf-yes-total').textContent=cached+' units';
    }
    function pause(){if(interval!==null){clearInterval(interval);interval=null;}$('kvf-toggle').textContent='Play';$('kvf-toggle').setAttribute('aria-pressed','true');}
    function play(){pause();$('kvf-toggle').textContent='Pause';$('kvf-toggle').setAttribute('aria-pressed','false');interval=setInterval(()=>{current=(current+1)%steps.length;render();},1550);}
    $('kvf-toggle').addEventListener('click',()=>interval===null?play():pause());
    $('kvf-restart').addEventListener('click',()=>{current=0;render();if(interval!==null)play();});
    $('kvf-next').addEventListener('click',()=>{pause();current=(current+1)%steps.length;render();});
    render();
    if(window.matchMedia&&window.matchMedia('(prefers-reduced-motion:reduce)').matches)pause();else play();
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