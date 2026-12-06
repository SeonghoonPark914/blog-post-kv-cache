/* Figure 1: staged token-by-token recomputation and early cache completion.
   Timed frames are schematic; GPU parallelism and actual CUDA timing differ.
   Figure 2 remains the existing memory-residency explorer. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const root = $('kvc-circuit');
  if(root){
    const examples=[
      {token:'on',prefix:['The','cat','sat','on'],past:['The','cat','sat'],next:'the',baseNo:3,baseYes:3},
      {token:'the',prefix:['The','cat','sat','on','the'],past:['The','cat','sat','on'],next:'mat',baseNo:7,baseYes:4}
    ];
    const frames=[];
    examples.forEach((e,ei)=>{
      frames.push({ei,kind:'start',i:-1});
      e.prefix.forEach((_,i)=>frames.push({ei,kind:'rebuild',i}));
      frames.push({ei,kind:'attention',i:e.prefix.length-1});
      frames.push({ei,kind:'output',i:e.prefix.length-1});
    });
    let frame=0,timer=null;
    const NS='http://www.w3.org/2000/svg';
    const make=(tag,attrs,text)=>{
      const e=document.createElementNS(NS,tag);
      for(const [k,v] of Object.entries(attrs||{}))e.setAttribute(k,String(v));
      if(text!==undefined)e.textContent=String(text);
      return e;
    };
    function add(parent,tag,attrs,text){
      const e=make(tag,attrs,text);parent.append(e);return e;
    }
    function markers(svg,id){
      const defs=add(svg,'defs',{});
      for(const [type,color] of [['normal','#8298a9'],['read','#2e82b4'],['write','#0d887c']]){
        const m=add(defs,'marker',{id:id+'-'+type,markerWidth:8,markerHeight:8,refX:6,refY:4,orient:'auto'});
        add(m,'path',{d:'M0 0 L7 4 L0 8',fill:'none',stroke:color,'stroke-width':1.7});
      }
    }
    function arrow(svg,id,d,type,active){
      add(svg,'path',{d,class:'kvf-svg-wire'+(type==='normal'?'':' kvf-'+type)+(active?' active':''),'marker-end':'url(#'+id+'-'+type+')'});
    }
    function txt(svg,x,y,str,cls,anchor){
      add(svg,'text',{x,y,class:cls||'kvf-svg-small','text-anchor':anchor||'start'},str);
    }
    function tile(svg,x,y,w,h,label,fill,stroke){
      add(svg,'rect',{x,y,width:w,height:h,rx:7,fill,stroke:stroke||'#c9d7e0'});
      txt(svg,x+w/2,y+h/2+4,label,'kvf-svg-slot','middle');
    }
    function wordRow(id,words,active){
      const row=$(id);row.replaceChildren();
      words.forEach((w,i)=>{
        const el=document.createElement('span');
        el.className='kvf-token'+(i===active?' new':'');
        el.textContent=w;row.append(el);
      });
    }
    function pipe(id,state,cached){
      const svg=$(id);svg.replaceChildren();markers(svg,id);
      const e=examples[state.ei],n=e.prefix.length;
      const rightPhase=state.kind==='start'?'input'
        :state.kind==='rebuild'
          ?state.i===0?'qkv':state.i===1?'read':state.i===2?'attention':'done'
          :'done';
      const doneRight=rightPhase==='done';
      const leftPhase=state.kind==='start'?'input':state.kind==='rebuild'?'qkv':state.kind;
      const accent=cached?'#e4f5ee':'#f9e7e7';
      txt(svg,18,22,cached?'WITH CACHE · REUSE PAST K/V':'NO CACHE · REBUILD ENTIRE PREFIX','kvf-svg-heading');
      const blocks=[
        {x:18,w:103,title:'Embedding',sub:cached?e.token:'full prefix'},
        {x:147,w:103,title:'Q / K / V',sub:cached?'new token':'each token'},
        {x:277,w:109,title:'Attention',sub:'query + keys'},
        {x:412,w:91,title:'Logits',sub:'→ '+e.next}
      ];
      const active=cached?rightPhase:leftPhase;
      const activeIndex=active==='input'?0:active==='qkv'?1:active==='read'||active==='attention'?2:active==='output'||active==='done'?3:-1;
      blocks.forEach((b,i)=>{
        add(svg,'rect',{x:b.x,y:46,width:b.w,height:58,rx:10,fill:i===activeIndex?accent:'#f1f6f8',stroke:i===activeIndex?(cached?'#87cdb9':'#e1aead'):'#d5e0e7'});
        txt(svg,b.x+b.w/2,69,b.title,'kvf-svg-title','middle');
        txt(svg,b.x+b.w/2,87,b.sub,'kvf-svg-small','middle');
      });
      arrow(svg,id,'M121 75 H147','normal',activeIndex>=1);
      arrow(svg,id,'M250 75 H277','normal',activeIndex>=2);
      arrow(svg,id,'M386 75 H412','normal',activeIndex>=3);
      const output=cached?doneRight:state.kind==='output';
      txt(svg,502,126,output?'OUTPUT READY: '+e.next:'OUTPUT: pending','kvf-svg-small','end');
      if(cached && doneRight){
        add(svg,'rect',{x:316,y:114,width:187,height:22,rx:7,fill:'#e2f4eb',stroke:'#a4d4c0'});
        txt(svg,408,128,state.kind==='output'?'DONE · BOTH READY':'DONE · WAITING FOR LEFT','kvf-svg-small','middle');
      }
      add(svg,'rect',{x:18,y:146,width:485,height:136,rx:10,fill:cached?'#f5fbfb':'#fbf8f8',stroke:cached?'#bddcd7':'#e3d8d8'});
      txt(svg,32,166,cached?'GPU HBM · PERSISTENT K/V':'TEMPORARY K/V · RECOMPUTED THIS PASS','kvf-svg-heading');
      const cellW=n===5?86:100,gap=8;
      let built=state.kind==='rebuild'?state.i+1:state.kind==='start'?0:n;
      if(cached)built=n;
      e.prefix.forEach((word,i)=>{
        const x=30+i*(cellW+gap);
        const ready=i<built,focus=!cached&&state.kind==='rebuild'&&i===state.i;
        const current=cached&&i===n-1;
        tile(svg,x,179,cellW,26,'K/V('+word+')',
          cached?(current?(doneRight?'#cceddf':'#e1f5ed'):'#e6f1f8'):
          focus?'#f5cfcf':ready?'#f6e4e4':'#eef2f5',
          focus?'#d87d7d':cached?'#b4d7d3':'#d5dde3');
      });
      if(cached){
        const isWrite=rightPhase==='qkv'||rightPhase==='attention';
        const isRead=rightPhase==='read'||rightPhase==='attention';
        arrow(svg,id,'M198 104 V140 H'+(30+(n-1)*(cellW+gap)+cellW/2)+' V179','write',isWrite);
        arrow(svg,id,'M'+(30+cellW/2)+' 179 V137 H331 V104','read',isRead);
        txt(svg,32,233,'READ: '+e.past.length+' earlier K/V entries → Attention','kvf-svg-small');
        txt(svg,32,253,'WRITE: K/V('+e.token+') · query attends to past + current','kvf-svg-small');
        txt(svg,32,273,doneRight?'Prediction '+e.next+' ready; GPU path now waits.':
            rightPhase==='qkv'?'Project Q/K/V('+e.token+') once.':
            rightPhase==='read'?'Load past K/V from GPU HBM.':
            rightPhase==='attention'?'Compute attention and append current K/V.':'New token entering decoder.','kvf-svg-note');
      }else{
        txt(svg,32,234,state.kind==='rebuild'?
           'REBUILD '+(state.i+1)+'/'+n+': computing K/V('+e.prefix[state.i]+')':
           state.kind==='attention'?'ALL K/V READY → Attention(Q('+e.token+'))':
           state.kind==='output'?'Attention complete → logits predict '+e.next:
           'Prefix queued: '+e.prefix.join(' · '),'kvf-svg-note');
        txt(svg,32,257,'Recomputed K/V is not retained for the next decoding step.','kvf-svg-small');
      }
    }
    function render(){
      const s=frames[frame],e=examples[s.ei],n=e.prefix.length;
      const rightPhase=s.kind==='start'?'input':s.kind==='rebuild'?
        s.i===0?'qkv':s.i===1?'read':s.i===2?'attention':'done':'done';
      const doneRight=rightPhase==='done';
      const doneLeft=s.kind==='output';
      const processed=s.kind==='start'?0:s.kind==='rebuild'?s.i+1:n;
      $('kvf-stage').textContent='Decode '+e.token+' → '+e.next;
      $('kvf-count').textContent=(frame+1)+' / '+frames.length+' · '+(doneRight&&!doneLeft?'Cache finished first':'');
      wordRow('kvf-no-tokens',e.prefix,s.kind==='rebuild'?s.i:n-1);
      wordRow('kvf-yes-tokens',[e.token],0);
      pipe('kvf-pipe-no',s,false);pipe('kvf-pipe-yes',s,true);
      $('kvf-no-work').textContent=processed+' / '+n;
      $('kvf-yes-work').textContent=(s.kind==='start'?'0':'1')+' / 1';
      $('kvf-no-total').textContent=(e.baseNo+processed)+' units';
      $('kvf-yes-total').textContent=(e.baseYes+(s.kind==='start'?0:1))+' units';
    }
    function stop(){
      if(timer!==null){clearInterval(timer);timer=null;}
      $('kvf-toggle').textContent='Play';
      $('kvf-toggle').setAttribute('aria-pressed','true');
    }
    function play(){
      stop();$('kvf-toggle').textContent='Pause';
      $('kvf-toggle').setAttribute('aria-pressed','false');
      timer=setInterval(()=>{frame=(frame+1)%frames.length;render();},1050);
    }
    $('kvf-toggle').addEventListener('click',()=>timer===null?play():stop());
    $('kvf-restart').addEventListener('click',()=>{frame=0;render();if(timer!==null)play();});
    $('kvf-next').addEventListener('click',()=>{stop();frame=(frame+1)%frames.length;render();});
    render();
    if(window.matchMedia&&window.matchMedia('(prefers-reduced-motion:reduce)').matches)stop();else play();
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