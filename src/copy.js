(function(){
const isZh=()=>document.documentElement.lang.startsWith('zh');
function fallback(text){
 const area=document.createElement('textarea');
 area.value=text;area.setAttribute('readonly','');area.style.cssText='position:fixed;top:0;left:-10000px';
 document.body.appendChild(area);area.select();
 let ok=false;
 try{ok=document.execCommand('copy');}finally{area.remove();}
 return ok;
}
document.addEventListener('click',async e=>{
 const btn=e.target.closest('button.copier');
 if(!btn)return;
 const text=btn.parentElement.querySelector('pre code').textContent;
 let ok=false;
 try{await navigator.clipboard.writeText(text);ok=true;}catch(_){try{ok=fallback(text);}catch(_){}}
 btn.textContent=ok?(isZh()?'已复制':'Copied'):(isZh()?'复制被拦截，请选取代码':'Select code to copy');
 btn.focus({preventScroll:true});
 clearTimeout(btn.timer);
 btn.timer=setTimeout(()=>btn.textContent=isZh()?'复制代码':'Copy code',2200);
});
document.addEventListener('copy',e=>{
 const sel=getSelection();if(!sel||sel.isCollapsed||!sel.rangeCount||!e.clipboardData)return;
 const r=sel.getRangeAt(0);
 let node=r.commonAncestorContainer;
 if(node.nodeType===3)node=node.parentElement;
 if(!node.closest('details.file pre'))return;
 e.clipboardData.setData('text/plain',r.cloneContents().textContent);
 e.preventDefault();
});
})();
