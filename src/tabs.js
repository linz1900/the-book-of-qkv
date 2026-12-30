
;(()=>{
const isZh=()=>document.documentElement.lang.startsWith("zh");
function attach(exp){
 if(exp.classList.contains('enhanced'))return;
 const group=exp.closest('section').querySelector('h3').id;
 const panels=[...exp.children].filter(c=>c.tagName==='DETAILS');
 const bar=document.createElement('div');bar.className='tabline';
 bar.setAttribute('role','tablist');bar.setAttribute('aria-label',group+(isZh()?' 实验':' experiment'));
 let tabs=[];
 function activate(j){
  tabs.forEach((el,i)=>{
   el.setAttribute('aria-selected',i===j?'true':'false');
   el.tabIndex=i===j?0:-1;
   panels[i].hidden=i!==j;
   panels[i].open=i===j;
  });
 }
 panels.forEach((p,i)=>{
  const b=document.createElement('button');b.type='button';b.setAttribute('role','tab');
  b.textContent=p.querySelector('summary').textContent;b.id=group+'-tab'+i;p.id=group+'-view'+i;
  b.setAttribute('aria-controls',p.id);
  p.setAttribute('role','tabpanel');p.setAttribute('aria-labelledby',b.id);p.tabIndex=0;
  b.onclick=()=>activate(i);
  b.addEventListener('keydown',ev=>{
   let j=['ArrowRight','ArrowLeft','Home','End'].indexOf(ev.key);
   if(j===-1)return;
   ev.preventDefault();const n=tabs.length;
   j=[(i+1)%n,(i-1+n)%n,0,n-1][j];activate(j);tabs[j].focus();
  });
  tabs.push(b);bar.append(b);
 });
 exp.classList.add('enhanced');exp.insertBefore(bar,panels[0]);activate(0);
}
document.addEventListener('toggle',e=>{
 const d=e.target;
 if(d.matches('details.answer')){
  const label=d.querySelector(':scope > summary');
  label.textContent=isZh()?(d.open?'收起解答':'查看解答'):(d.open?'Hide answer':'Show answer');
 }
 if(d.matches('details.experiment')&&d.open)attach(d);
},true);
function reveal(){
 const t=document.getElementById(location.hash.slice(1));
 if(!t)return;
 let d=t.closest('details.answer');
 if(d&&!d.open){d.open=true;requestAnimationFrame(()=>t.scrollIntoView());}
}
window.addEventListener('hashchange',reveal);
if(location.hash)reveal();
})();
