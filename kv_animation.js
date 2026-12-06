/* Figure 1: causal prefill and incremental decode; schematic token-forward proxy. */
(()=>{
 'use strict';
 const $=id=>document.getElementById(id);
 const root=$('kvc-circuit');
 if(root){
  const stages=[
   {label:'Prompt prefill',words:['The','cat','sat'],read:0,write:3},
   {label:'Decode · input "on"',words:['The','cat','sat','on'],read:3,write:1},
   {label:'Decode · input "the"',words:['The','cat','sat','on','the'],read:4,write:1},
   {label:'Decode · input "mat"',words:['The','cat','sat','on','the','mat'],read:5,write:1}
  ];
  let index=0,interval=null;
  function tokens(id,items,onlyNew){
   const row=$(id);row.replaceChildren();
   for(const [i,w] of items.entries()){
    const el=document.createElement('span');
    el.className='kvf-token'+(i===items.length-1&&!onlyNew?' new':onlyNew?' new':'');
    el.textContent=w;
    row.append(el);
   }
  }
  function cacheSlots(items){
   const row=$('kvf-slots');row.replaceChildren();
   for(const [i,w] of items.entries()){
    const el=document.createElement('span');
    el.className='kvf-slot'+(i===items.length-1?' fresh':'');
    el.textContent='K/V '+(i+1);
    el.title='Keys and values for "'+w+'" across the layers';
    row.append(el);
   }
  }
  function accumulated(step,cached){
   let value=0;
   for(let i=0;i<=step;i++)value+=cached?(i===0?3:1):stages[i].words.length;
   return value;
  }
  function render(){
   const s=stages[index],n=s.words.length,prefill=index===0;
   $('kvf-stage').textContent=s.label;
   $('kvf-count').textContent=(index+1)+' / '+stages.length;
   tokens('kvf-no-tokens',s.words,false);
   tokens('kvf-yes-tokens',prefill?s.words:[s.words[n-1]],true);
   cacheSlots(s.words);
   $('kvf-no-work').textContent=n+' tokens';
   $('kvf-yes-work').textContent=(prefill?3:1)+' token'+(prefill?'s':'');
   $('kvf-no-total').textContent=accumulated(index,false)+' units';
   $('kvf-yes-total').textContent=accumulated(index,true)+' units';
   const arrows=$('kvf-arrows');
   arrows.classList.toggle('is-reading',s.read>0);
   arrows.classList.toggle('is-writing',s.write>0);
   $('kvf-read-count').textContent=prefill?'—':s.read+' cached positions';
   $('kvf-write-count').textContent=prefill?'Write prompt K/V':'Append K/V for 1 token';
  }
  function pause(){
   if(interval!==null){clearInterval(interval);interval=null;}
   $('kvf-toggle').textContent='Play';
   $('kvf-toggle').setAttribute('aria-pressed','true');
  }
  function play(){
   if(interval!==null)clearInterval(interval);
   $('kvf-toggle').textContent='Pause';
   $('kvf-toggle').setAttribute('aria-pressed','false');
   interval=setInterval(()=>{index=(index+1)%stages.length;render();},2600);
  }
  $('kvf-toggle').addEventListener('click',()=>interval===null?play():pause());
  $('kvf-restart').addEventListener('click',()=>{index=0;render();if(interval!==null)play();});
  render();
  if(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches)pause();else play();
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