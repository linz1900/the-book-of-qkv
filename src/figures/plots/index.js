// Numerical figure library. The plot functions are pure and share no reader state.
;(function () {
'use strict';
const teal='#8be4cb',blue='#9fcfff',ink='#efeefa',coral='#ffbc7b',mint='#275f5c',peach='#734638',line='#77749b',cloud='#38365a';
const n2=x=>Number(x.toFixed(3)).toString(),sum=a=>a.reduce((s,x)=>s+x,0),seq=n=>Array.from({length:n},(_,i)=>i);
const esc=t=>String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
const txt=(x,y,t,c=ink,s=15,w=600,a='middle')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+s+'" font-weight="'+w+'" text-anchor="'+a+'">'+esc(t)+'</text>';
const rect=(x,y,w,h,c,r=7)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+c+'"/>';
const circle=(x,y,r,c,b='none',w=1)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="'+b+'" stroke-width="'+w+'"/>';
const ln=(x,y,u,v,c=line,w=2,d='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+d+'" stroke-linecap="round"/>';
const path=(pts,c=teal,w=3)=>'<polyline points="'+pts.map(p=>p.join(',')).join(' ')+'" fill="none" stroke="'+c+'" stroke-width="'+w+'" stroke-linejoin="round"/>';
function arrow(x,y,u,v,c,w=2){let th=Math.atan2(v-y,u-x);return ln(x,y,u,v,c,w)+[-.55,.55].map(a=>ln(u,v,u-9*Math.cos(th+a),v-9*Math.sin(th+a),c,w)).join('')}
const S=a=>{let e=a.map(x=>Math.exp(x-Math.max(...a)));return e.map(x=>x/sum(e))};
function art(type,lang,values){
const T=(a,b)=>lang?b:a;let g='',desc='',title='',controls=[],read='';
const setup=(a,b,rows,zh,en)=>{title=T(a,b);desc=T(zh,en);controls=rows.map(([z,e,min,max,v,step=1],i)=>({name:T(z,e),min,max,v:values?.[i]??v,step}));return controls.map(x=>x.v)};
const cell=(x,y,w,h,label,color=mint,tc=ink,s=15)=>rect(x,y,w,h,color)+txt(x+w/2,y+h/2+5,label,tc,s,650);
const bar=(x,y,len,color)=>rect(x,y,len,18,color,4);
if(type==='rope'){
 let [q,k,shift,f]=setup('两根指针一起转','Watch two directions rotate',[['查询位置','Query',0,10,1],['键位置','Key',0,10,4],['一起平移','Shift both',0,8,0],['每步角度','Degrees per step',5,60,30,5]],'蓝色是查询 Q，橙色是键 K。两根指针起初都朝右。先只移 K，再一起平移。第二次两根指针都转了，夹角和点积保持不变。实际模型把相邻或约定配对的维度分组，每组转速可以不同。','Blue is Q and orange is K. Both start pointing right. Move K alone, then shift both positions. The second move changes both directions yet preserves the angle between them and their dot product. Real models use many coordinate pairs with different speeds.');
 let a=(q+shift)*f*Math.PI/180,b=(k+shift)*f*Math.PI/180,x=159,y=116;
 g+=circle(x,y,84,'#242342',line,1.5)+ln(x-102,y,x+102,y,line,1)+ln(x,13,x,217,line,1);
 for(let i=0;i<12;i++) g+=circle(x+84*Math.cos(i*Math.PI/6),y+84*Math.sin(i*Math.PI/6),2.5,line);
 for(let [ang,col,r] of [[a,blue,79],[b,coral,63]])g+=arrow(x,y,x+r*Math.cos(ang),y-r*Math.sin(ang),col,4);
 g+=circle(x,y,4,ink)+txt(430,42,'Q  ·  '+(q+shift)+' × '+f+'°',blue,18)+txt(430,75,'K  ·  '+(k+shift)+' × '+f+'°',coral,18);
 let dot=Math.cos(a-b);
 g+=txt(430,129,'Q · K  =  '+n2(dot),ink,24)+ln(314,164,546,164,line,6)+circle(430+115*dot,164,8,teal)+txt(314,190,'−1')+txt(430,190,'0')+txt(546,190,'1');
 read=T('位置差 ','Position gap ')+(k-q)+T('，有向角度差 ','  /  Signed rotation ')+((k-q)*f)+'°';
}else if(type==='attn'||type==='cross'){
 let cross=type==='cross';
 let [row,t,mask]=setup(cross?'一个词从图像里读到了什么？':'点一行，看看它能读到谁',cross?'A text query reads image patches':'Select a row to see what it reads',[['查询行','Query row',0,3,2],['温度','Temperature',.25,3,1,.25],cross?['关闭右下图块','Hide last patch',0,1,0]:['遮住未来','Hide future',0,1,1]],'每行代表一个查询，每列提供一个值。数字是权重，颜色越亮占比越大。灰格不参与计算。右侧把选中行的权重依次乘以 2、4、6、8，再相加。图中使用固定示例分数。','Each row is a query. Columns supply values. Brighter cells have higher weights, gray cells are excluded. On the right, multiply the selected weights by 2, 4, 6 and 8, then add. These are fixed example scores.');
 let scores=[[2,1,0,1],[1,2,1,0],[0,1,2,3],[1,2,0,2]];
 for(let i=0;i<4;i++){g+=txt(90+63*i,24,(cross?'P':'K')+i);
 let p=S(scores[i].map((s,j)=>mask&&(cross?j===3:j>i)?-Infinity:s/t)),y=35+46*i;
 g+='<g data-row="'+i+'" style="cursor:pointer">'+(i===row?rect(7,y-3,314,45,'#674837'):'')+txt(32,y+25,'Q'+i,i===row?coral:ink);
 p.forEach((v,j)=>{let col='rgb('+[38+v*92,70+v*161,85+v*117].map(Math.round).join(',')+')';g+=cell(61+j*63,y,58,39,v?v.toFixed(2):'×',v?col:cloud,v>.41?'#10152d':ink,14)});g+='</g>';
 if(i===row){g+=txt(466,23,T('每列的贡献','Weighted contributions'));let total=0;p.forEach((v,j)=>{let z=v*(2*j+2);total+=z;g+=txt(354,56+j*31,'V'+j,ink,13)+bar(378,43+j*31,145*z/8,teal)+txt(580,57+j*31,n2(z),ink,13,600,'end')});g+=txt(464,200,'Σ  =  '+n2(total),teal,24);read=T('选中行的原始分数 ','Selected raw scores ')+scores[i].join('  ·  ')+T('，再除以温度并应用遮挡。',' before temperature and masking.')}
 }
}else if(type==='resume'){
 let [s]=setup('十个字节的断点续传','Resume a ten-byte file',[['响应编号','Response case',1,4,2]],'蓝色是已存的 ABCD。切换响应，比较直接追加的结果与安全做法。第 4 种响应长度正确，但 E 被换成了 X。仅核对长度会放过它。','Blue marks the cached ABCD. Change the response and compare blind append with the safe action. Case 4 has the expected length but X replaced E. A size check misses it.');
 let body=['EFGHIJ','ABCDEFGHIJ','FGHIJ','XFGHIJ'][s-1],r=['206 · 4–9','200 · 0–9','206 · 5–9','206 · 4–9'][s-1];
 [T('已有','Cached'),r,T('直接追加','Append')].forEach((x,i)=>{g+=txt(12,46+56*i,x,ink,14,600,'start');Array.from(['ABCD',body,'ABCD'+body][i]).forEach((c,j)=>g+=cell(129+32*j,23+56*i,29,34,c,(i===0||i===2&&j<4)?'#3e5486':c==='X'?peach:mint))});
 let msg=[T('核验后发布','Verify, then publish'),T('新文件从零写起','Restart from byte zero'),T('拒绝错误区间','Reject wrong range'),T('校验失败，隔离后重下','Quarantine and refetch')][s-1];
 g+=txt(300,209,(4+body.length)+' / 10    ·    '+msg,s===1?teal:coral,19);read='Range: bytes=4-   →   '+r;
}else if(type==='grad'){
 let [w,lr]=setup('走一步，损失降了吗？','Does one step lower the loss?',[['当前权重','Weight',0,5,1,.1],['学习率','Learning rate',0,.7,.1,.05]],'横轴是权重，纵轴是预测的损失。蓝点是当前值，橙点是更新结果。把学习率从 0.1 调到 0.5，再调到 0.6，观察什么时候会越过谷底。','Weight runs horizontally and loss vertically. Blue marks the current value, orange the update. Increase the learning rate from 0.1 to 0.5 and then 0.6. Watch when the step overshoots.');
 let loss=w=>(2*w-5)**2/2,u=w-lr*2*(2*w-5),x=v=>300+56*(v-2.5),y=v=>191-loss(v)*4;
 g+=ln(25,191,575,191)+path(seq(97).map(i=>[x(i/10-2.3),y(i/10-2.3)]),teal,3)+ln(x(w),y(w),x(w),191,blue,1,'4 4')+ln(x(u),y(u),x(u),191,coral,1,'4 4')+arrow(x(w),y(w),x(u),y(u),ink)+circle(x(w),y(w),7,blue)+circle(x(u),y(u),6,coral)+txt(300,215,'w = 2.5')+txt(300,36,'L  '+n2(loss(w))+'  →  '+n2(loss(u)),ink,23);
 read='w  '+n2(w)+' → '+n2(u)+'    /    '+T('梯度 ','Gradient ')+n2(2*(2*w-5));
}else if(type==='nn'){
 let [a,b,back]=setup('从左往右预测，从右往左找误差','Predict forward, trace gradients backward',[['输入 1','Input 1',0,5,3],['输入 2','Input 2',0,5,1],['显示反传','Backward pass',0,1,0]],'先算两个方向的差，负值截为零，再加权得到预测。切到反传，箭头反向，节点显示损失对该处的导数。灰线表示 ReLU 截住了反向信号。目标始终为 3。','Subtract the inputs in both orders, clip negatives to zero, then combine. In backward mode the arrows reverse and the nodes show loss derivatives. Gray means ReLU blocks a path. The target is always 3.');
 let h=[Math.max(0,a-b),Math.max(0,b-a)],p=2*h[0]-h[1]+1,e=p-3,g0=h[0]?2*e:0,g1=h[1]?-e:0;
 for(let x of [78,283,512])g+=txt(x,25,(back?'∂L / ∂':'')+({78:'x',283:'z',512:'p'})[x],ink,16);
 for(let i=0;i<2;i++){let y=72+100*i;for(let j=0;j<2;j++){let v=72+100*j;g+=back?arrow(249,v,113,y,h[j]?coral:line):arrow(113,y,249,v,teal)}
 g+=back?arrow(475,122,318,y,h[i]?coral:line):arrow(318,y,475,122,teal);
 g+=circle(78,y,28,'#354d7b')+txt(78,y+6,back?[g0-g1,g1-g0][i]:[a,b][i],blue,19)+circle(283,y,29,h[i]?mint:cloud)+txt(283,y+5,back?[g0,g1][i]:[a-b,b-a][i],ink,19)+txt(381,y-13,back?'':('h = '+h[i]),teal,15)}
 g+=circle(512,122,32,peach)+txt(512,128,back?e:p,coral,20);
 read=back?'∂L/∂W₁₁ = '+g0+' × '+a+' = '+(g0*a):'p = 2 × '+h[0]+' − '+h[1]+' + 1 = '+p;
}else if(type==='transform'){
 let [i]=setup('走过一个解码器块','Walk a decoder block',[['查看步骤','Inspect step',1,6,2]],'沿箭头选一个计算步骤。两条弧线绕过子层，将原输入加回来。用同一行向量追踪每一次变化。图中省略 dropout，采用先归一化的示例。','Select a stage. The two paths arching over the sublayers add the input back. Follow one row through the block. This example uses pre-normalization and omits dropout.');
 let labs=['Norm','Attn','+','Norm','FFN','+'],words=[T('整理每个位置的特征尺度','Rescale each token’s features'),T('从允许的位置汇总信息','Mix information across visible positions'),T('把进入注意力前的输入加回来','Add the original block input'),T('再次整理尺度，供前馈层使用','Rescale the updated features'),T('逐位置加工各自的特征','Transform features at each position'),T('加回第 3 步的结果','Add the result of step 3')];
 g+=path([[18,104],[10,104],[10,38],[249,38],[249,75]],blue,2)+path([[296,104],[296,38],[540,38],[540,75]],blue,2);
 labs.forEach((s,j)=>{let x=18+97*j;g+='<g data-row="'+(j+1)+'" style="cursor:pointer">'+cell(x,78,74,52,s,j+1===i?teal:cloud,j+1===i?'#141930':ink,17)+'</g>';if(j<5)g+=arrow(x+75,104,x+95,104,ink,1.7)});
 g+=txt(300,184,i+'  /  '+words[i-1],ink,19);read='[B, T, D]   →   [B, T, D]';

 }else if(type==='heads'){
 let [exp]=setup('八个查询头如何分组','Who shares keys and values?',[['KV 头数的指数','log₂ of KV heads',0,3,1]],'上排有八个查询头。把下排改成一个、两个、四个或八个头。每个查询头沿线读取对应的键和值。共享越多，要保存的键值越少。','The top row has eight query heads. Choose one, two, four or eight KV heads below. Follow each link to its keys and values. More sharing shrinks KV storage.');
 let count=2**exp;
 for(let i=0;i<8;i++){let x=48+i*72,y=12+(Math.floor(i*count/8)+.5)*576/count;g+=ln(x,69,y,149,i%2?blue:teal,2.4)+cell(x-29,25,58,43,'Q'+i,'#3e5486')}
 for(let i=0;i<count;i++)g+=cell(12+(i+.5)*576/count-30,149,60,46,'KV'+i,mint);
 read=(count==1?'MQA':count==8?'MHA':'GQA')+'   ·   '+count+' KV   ·   '+100*count/8+T('% 的原始 KV 占用','% of full KV storage');
}else if(type==='kv'||type==='window'){
 let win=type==='window';
 let [m,k]=setup(win?'窗口里还剩哪些位置？':'页是怎样分配的？',win?'Which positions survive?':'When does a new page open?',[['已写位置数','Tokens written',1,16,10],[win?'窗口宽度':'每页容量',win?'Window width':'Page size',1,8,4]],win?'蓝色格子是已淘汰的位置。每写入一个新词，比较缓存最左侧的编号和原文中的下标。':'每个方格是一个槽位。绿色已经写入，橙色代表最后一页已分配但还没用的空间。长度刚超过整页时会发生什么？',win?'Blue cells have been evicted. After each new token, compare the leftmost retained index with its position in the original text.':'Each square is a slot. Green means written. Orange marks allocated space left on the last page. Add one token beyond a full page.');
 let alloc=Math.ceil(m/k)*k;
 for(let j=0;j<(win?16:Math.max(16,alloc));j++){
 let x=28+(j%8)*69,y=16+Math.floor(j/8)*67;
 g+=cell(x,y,59,42,j<m?j:'·',win?(j<m-k?'#504a79':j<m?mint:cloud):j<m?mint:j<alloc?peach:cloud);
 if(!win&&j<alloc)g+=txt(x+29,y+57,'P'+Math.floor(j/k),teal,12)}
 if(win)g+=txt(300,196,'['+seq(Math.min(m,k)).map(i=>i+Math.max(0,m-k)).join(', ')+']',teal,23);
 read=win?T('下一个绝对位置 ','Next absolute position ')+m:T('页数 ','Pages ')+alloc/k+'    /    '+T('空槽 ','Unused slots ')+(alloc-m);
}else if(type==='sample'||type==='soft'){
 let soft=type==='soft';
 let [t,p]=setup('分数变成概率','Turn scores into probabilities',[['温度','Temperature',.2,3,1,.1],['保留概率阈值','Top-p mass',.1,1,soft?1:.8,.05]],'五个候选得分从 4 递减到 0。先改变温度，观察概率怎样集中。再降低 top-p，只保留累计概率达到阈值所需的最短前缀。右列是重新归一化后的概率。','Scores run from 4 down to 0. Adjust temperature to change concentration. Lower top-p to keep the shortest prefix reaching the threshold. The right column shows renormalized probabilities.');
 let probs=S([4,3,2,1,0].map(v=>v/t)),keep=0,c=0;
 while(c<p&&keep<5)c+=probs[keep++];
 g+=txt(169,23,'Softmax',ink,15)+txt(447,23,'Top-p',ink,15);
 probs.forEach((v,j)=>{let y=39+36*j;g+=txt(25,y+14,'ABCDE'[j])+bar(48,y,193*v,j<keep?blue:line)+txt(281,y+14,v.toFixed(3),ink,14)+bar(330,y,j<keep?188*v/c:0,teal)+txt(560,y+14,j<keep?(v/c).toFixed(3):'×',j<keep?ink:coral,14)});
 read=T('留下 ','Keep ')+keep+' / 5     ·     '+T('保留质量 ','Retained mass ')+n2(c);
}else if(type==='pack'||type==='pad'){
 let pack=type==='pack';
 let [a,b,w]=setup(pack?'把三段话接起来':'补在左边还是右边？',pack?'Pack three sequences':'Which side should get padding?',[['长度 A','Length A',1,6,3],['长度 B','Length B',1,6,5],pack?['行宽','Width',6,10,8]:['左侧补齐','Pad left',0,1,1]],pack?'三种颜色代表不同的句子，按顺序填满一行再换行。跨句时即使两个词紧挨着，也不要用前一句最后的词去预测下一句的开头。':'灰色格子是补位。先把短句减到一个词，再换填充方向。若解码器总读最后一格，哪一种能读到真正的末词？',pack?'Each color is one sentence. Fill rows in order. Even if neighbors share a row, suppress the prediction that would cross a sentence boundary.':'Gray cells are padding. Shorten one row to a single token and switch sides. Which layout keeps the last real token in the rightmost column?');
 let width=pack?w:Math.max(a,b,4),rows=[a,b,4].map((n,i)=>seq(n).map(j=>['ABC'[i]+j,[mint,peach,'#3e5486'][i]]));
 let data=pack?rows.flat():rows.flatMap(r=>seq(width).map(i=>r[i-(w?width-r.length:0)]));
 let n=pack?Math.ceil(data.length/width):3;
 for(let j=0;j<n*width;j++){let d=data[j],x=26+(j%width)*550/width,y=24+Math.floor(j/width)*63;g+=cell(x,y,550/width-6,49,d?d[0]:'—',d?d[1]:cloud)}
 read=T('有效位置 ','Real tokens ')+(a+b+4)+' / '+n*width+'   ·   '+n2(100*(a+b+4)/(n*width))+'%';
}else if(type==='patch'){
 let [r,c]=setup('一张图怎样变成一串词','From an image to a token sequence',[['图块边长','Patch width',1,4,2],['选中图块','Selected patch',0,15,1]],'左侧是 4×4 的像素表，右侧按从左到右、从上到下的顺序排列图块。橙色标出相同的一块。边长为 3 时，本例在右侧和下方补零。','Pixels form a 4×4 grid. Patches are listed in row-major order. Orange marks the selected patch. Width 3 requires padding on the bottom and right in this example.');
 let z=Math.ceil(4/r),p=c%(z*z),v=[];
 for(let j=0;j<(z*r)**2;j++){let i=Math.floor(j/(z*r)),k=j%(z*r),pid=Math.floor(i/r)*z+Math.floor(k/r),real=i<4&&k<4,x=30+180*k/(z*r),y=18+180*i/(z*r);
 g+=cell(x,y,180/(z*r)-3,180/(z*r)-3,real?4*i+k:'·',pid===p?peach:!real?cloud:pid%2?'#3e5486':mint,ink,13);if(pid===p)v.push(real?4*i+k:0)}
 g+=arrow(228,108,270,108,teal);
 for(let i=0;i<z*z;i++)g+=cell(310+63*(i%4),25+44*Math.floor(i/4),57,39,'P'+i,i===p?peach:mint);
 read='P'+p+' = ['+v.join(', ')+']    ·   '+z*z+' tokens';
}else if(type==='pool'){
 let [a,b]=setup('把每两格合成一格','Pool two positions at a time',[['第 4 格有效','Slot 4 is valid',0,1,0],['第 6 格有效','Slot 6 is valid',0,1,1]],'试着让第四格的零从填充变成真实数据。分子没变，分母却从 1 变成了 2。灰格不计入均值。','Turn the zero in slot four from padding into a reading. The sum is unchanged, but the denominator doubles. Gray cells do not count.');
 [2,4,8,0,6,0].forEach((x,i)=>{let ok=[1,1,1,a,1,b][i];g+=cell(23+94*i,25,84,45,ok?x:'PAD',ok?mint:cloud)+arrow(65+94*i,76,112+188*Math.floor(i/2),144,ok?teal:line)});
 [3,8/(a+1),6/(b+1)].forEach((x,i)=>g+=cell(52+188*i,148,120,50,x,peach));
 read='6 → 3   ·   '+T('各组有效个数 ','Counts ')+[2,a+1,b+1].join(' / ');
}else if(type==='batch'){
 let [a,b]=setup('小批次如何合成一次更新','From microbatches to updates',[['小批次数','Microbatches',1,12,10],['累积步数','Accumulate',1,6,4]],'每格是一个小批次。箭头代表更新。这里约定最后不足一组也更新一次，按实际样本数取平均。换成丢弃尾组的策略会少几次更新？','A cell is one microbatch. Arrows mark updates. Flush a short tail and average by actual examples. How many updates would a drop-tail policy skip?');
 for(let j=0;j<a;j++){let x=21+j*47;g+=cell(x,53,42,46,j+1,Math.floor(j/b)%2?peach:mint);if((j+1)%b==0||j===a-1)g+=arrow(x+21,102,x+21,157,teal)+txt(x+21,183,'S'+(Math.floor(j/b)+1),ink,14)}
 read=a+T(' 个小批次，',' batches, ')+Math.ceil(a/b)+T(' 次参数更新',' updates');
}else if(type==='split'){
 let [i,j]=setup('标签到什么时候才可用？','When does the label arrive?',[['当前时点','Cutoff',3,10,7],['向后看几步','Label horizon',1,4,2]],'绿色样本的答案已经到达。橙色样本虽然有输入，答案却在切分线之后。改变预测跨度，看最后一条能训练的样本如何移动。','Green rows have known labels. Orange rows have inputs but outcomes beyond the cutoff. Increase the horizon and find the last usable training example.');
 for(let k=1;k<=12;k++)g+=cell(15+(k-1)*48,89,42,45,k,k+j<=i?mint:k<=i?peach:cloud);
 g+=ln(12+48*i,32,12+48*i,180,coral,3)+txt(12+48*i,205,T('现在','Now'),coral,15);
 read=T('最后可用下标 ','Last eligible index ')+(i-j>0?i-j:'—');
}else if(type==='dot'){
 let [a,b]=setup('一个数字怎样影响最后的总和','How one input changes a total',[['咖啡份数','Coffee',0,6,2],['牛奶份数','Milk',0,6,3]],'左侧每行把用量乘以价格。右侧把两项贡献和固定成本 2 加起来。每次只动一项输入，看总和改变多少。','Multiply quantities by their prices on the left. Add both contributions and fixed cost 2 on the right. Vary one input at a time and watch the total.');
 [a,b].forEach((v,i)=>{g+=cell(20,37+98*i,143,54,v+' × '+[4,1][i],i?peach:mint)+arrow(170,64+98*i,218,64+98*i,teal)+cell(227,37+98*i,90,54,[4*a,b][i],cloud)+arrow(324,64+98*i,396,112,teal)});
 g+=cell(406,83,164,60,'+ 2  =  '+(4*a+b+2),'#3e5486',ink,21);read='x · w + b  =  '+(4*a+b+2);
}else if(type==='mean'){
 let [u,v,w,n]=setup('在哪些窗口里能求平均？','Which windows have a mean?',[['读数 A','Reading A',0,10,2],['读数 B','Reading B',0,10,4],['读数 C','Reading C',0,10,9],['有效读数个数','Valid prefix length',0,3,3]],'只取开头 n 个读数。将它们都改为零，再把 n 调到零。前者有平均值，后者没有分母。','Keep the first n readings. Set the readings to zero and then set n to zero. A nonempty window of zeros has mean zero. An empty window has no denominator.');
 let a=[u,v,w].slice(0,n),m=n?sum(a)/n:null;
 [u,v,w].forEach((x,i)=>g+=rect(65+i*142,186-15*x,84,15*x,i>=n?cloud:[mint,'#47639f',peach][i],4)+txt(107+142*i,207,'ABC'[i]+' = '+(i<n?x:'—')));
 if(n)g+=ln(22,186-15*m,482,186-15*m,teal,2.5)+txt(533,192-15*m,n2(m),teal,22);else g+=txt(515,103,'None',coral,22);read=n?'('+a.join(' + ')+') ÷ '+n+' = '+n2(m):'mean([]) → None';
}else return null;
return {controls,desc,title,read,svg:'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 228" role="img" aria-label="'+esc(title)+'" style="width:100%;display:block;font-family:inherit">'+g+'</svg>'}
}


function labGraph(holder,lang,v) {
 const id=holder.dataset.id, T=(z,e)=>lang?e:z, f=n2, clean=x=>String(x).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
 const alias={F81:'cross',F90:'attn',F91:'transform',F175:'heads',F204:'patch',F257:'kv'};
 if(alias[id])return art(alias[id],lang,v);
 const data=true,controls=[];
 let title='',read='',desc='',svg='';
 const c=(z,e,min,max,orig,step=1)=>{const val=v[controls.length]??orig;controls.push({name:T(z,e),min,max,v:val,step});return val};
 const box=(x,y,w,t,b=mint,a=ink,h=39,sz=16)=>rect(x,y,w,h,b,5)+txt(x+w/2,y+h/2+5,t,a,sz);
 const bars=(labels,ns,sel=-1)=>{
 const words={'raw':'原始值','corrected':'校正后','start':'起始值','weighted':'加权均值','equal':'等权均值','tokens':'词元','code points':'码点','UTF-8 bytes':'UTF-8 字节','untied':'不共享','tied':'共享','batch 1 × 3':'第一批 × 3','batch 2 × 2':'第二批 × 2','total NLL':'总负对数似然','base':'基准','raw Δ':'原始 Δ','scaled Δ':'缩放后 Δ','output':'输出','signal':'信号','noise':'噪声','old × scale':'旧和 × 比例','new':'新增','sum':'和','accuracy (%)':'准确率 (%)','recall (%)':'召回率 (%)','total':'合计','first':'首选','fallback':'备选','drop':'丢弃','before':'之前','after':'之后','scaled':'缩放后','codes':'编码','scales':'尺度','grad':'梯度','moments':'矩估计','read A':'读 A','read B':'读 B','write C':'写 C','full':'完整','tile':'分块','busy':'工作','idle':'空闲','gap 1':'间隔 1','gap 2':'间隔 2','fixed':'固定批次','continuous':'连续批处理','confidence':'置信度','accuracy':'准确率','B wins':'B 胜','A wins':'A 胜','tie':'平局','score':'得分','late mask':'延迟遮挡','weight':'权重','weight × V':'权重 × V','loss':'损失','chosen':'偏好项','rejected':'非偏好项','near':'近邻','near / r':'近邻 / r','dense':'稠密','mean':'均值','input':'输入','A + B count':'A、B 参数数'};
 if(!lang)labels=labels.map(x=>Object.hasOwn(words,x)?words[x]:x);
 let a=Math.min(0,...ns),b=Math.max(0,...ns),scale=344/(b-a||1),zero=140-a*scale,d=194/ns.length;
 svg+=ln(zero,12,zero,216,ink,1);
 ns.forEach((val,i)=>{let y=17+(i+.5)*d,h=Math.min(26,.62*d);svg+='<g'+(sel<0?'':' data-row="'+i+'"')+'>'+txt(129,y+5,labels[i],i===sel?coral:ink,14,600,'end')+rect(Math.min(zero,zero+val*scale),y-h/2,Math.abs(val*scale),h,i===sel?coral:i%2?blue:teal,3)+txt(586,y+5,(Math.abs(val)>99999||val&&Math.abs(val)<.001?val.toExponential(2):f(val)),ink,14,600,'end')+'</g>'})
 };
if(id==='F71'){
   let j=c('已知输入个数','Known input count',1,4,4),stage=c('已计算到第几层','Completed layers',0,2,0)
   title=T('已知前缀内，哪些行能并行？','Which rows can run together?')
   for(let r=0;r<3;r++){
     svg+=txt(61,51+65*r,[T('输入','Input'),'L1','L2'][r])
     for(let col=0;col<4;col++){
       const status=col>=j?0:r<=stage?1:r===stage+1?2:3
       svg+=box(125+116*col,25+65*r,104,status===0?'—':status===1?'✓':status===2?'→':'…',[cloud,mint,peach,'#3e5486'][status])
     }
   }
   read=T('下一层可同时计算的行数 ','Rows ready for the next layer ')+(stage<2?j:0)
   desc=T('绿色行已知，橙色行可并行计算。每层仍屏蔽未来项。破折号处的词元尚未给出，不能提前计算它们的行。','Green entries are ready. Orange entries can be calculated together. Each layer still masks future positions. Dashes mark missing inputs. Their rows cannot be computed yet.')
 }else if(id==='F72'){
   let m=c('读取方式','Attention type',0,2,1),j=c('查询行，从 0 开始','Query row from zero',0,1,0)
   title=[T('编码器自注意力','Encoder self-attention'),T('解码器自注意力','Decoder self-attention'),T('交叉注意力','Cross-attention')][m]
   let nh=m===0?3:2,nw=m===1?2:3
   for(let i=0;i<nh;i++){
     svg+=txt(82,80+i*56,(m===0?T('源 ','source '):T('目标 ','target '))+i,i===j?coral:ink)
     for(let k=0;k<nw;k++){
       if(!i)svg+=txt(212+k*137,34,(m===1?T('目标 ','target '):T('源 ','source '))+k)
       const v=m!==1||k<=i
       svg+=box(154+k*137,55+i*56,116,v?'1':'0',v?i===j?peach:mint:cloud)
     }
   }
   read='Q['+j+'] → '+(m===1?j+1:nw)+T(' 列',' columns')
   desc=T('0 为编码器，1 为解码器，2 为交叉注意力。沿用三个源词和两个目标输入，无填充。表中 1 表示可见。','0 selects encoder, 1 decoder and 2 cross-attention. Three source tokens and two target inputs, no padding. Entries marked 1 are visible.')
 }else if(id==='F75'){
   let q=c('查询 q','Query q',-2,2,1,.25),k=c('第二个键','Second key',-3,3,1,.25),v=c('第二个值','Second value',-8,10,6)
   let w=S([0,q*k]),g=[w[0]*2,w[1]*v]
   title=T('单独修改查询、键或值','Change the query, a key or a value')
   bars(['q k₁','q k₂','w₁','w₂','w₁ v₁','w₂ v₂'],[0,q*k,...w,...g])
   read='K = [0, '+k+']    ·    V = [2, '+v+']    ·    y = '+f(sum(g))
   desc=T('单通道，两个键均可见。单改值时，匹配分数和权重不变。若查询为零，再改变键还能影响结果吗？','One channel, two visible keys. Changing a value alone leaves the scores and weights fixed. Can a key change the result when the query is zero?')
 }else if(id==='F80'){
   let p=c('第一头读首项的权重','First head, weight on first value',0,1,.25,.05),q=c('第二头读首项的权重','Second head, weight on first value',0,1,.75,.05)
   let a=2*p+6*(1-p),b=10*q+18*(1-q)
   title=T('每个头有自己的分母','Each head normalizes separately')
   for(const [i,vals] of [[0,[2,6]],[1,[10,18]]]){
     let w=[p,q][i],y=45+85*i
     svg+=txt(50,26+i*85,'H'+(i+1))
     svg+=box(15,y,142,f(w)+' × '+vals[0])+txt(173,y+24,'+')+box(191,y,142,f(1-w)+' × '+vals[1])+arrow(349,y+20,423,y+20,teal)+box(442,y,120,f([a,b][i]),peach)
   }
   read=T('拼接后 ','Concatenated ')+ '['+f(a)+', '+f(b)+']'
   desc=T('两个单通道头读取同样的两个位置。只改变一个头的权重，检查拼接后另一个分量是否保持不变。','Two scalar heads read the same two positions. Vary one head’s weights. The other component must stay fixed before the output projection.')
 }else if(id==='F84'){
   const a=c('原始查询位置 m','Initial query m',0,9,2),b=c('原始键位置 n','Initial key n',0,9,3),both=c('共同平移','Shift both',0,6,0),w=c('每步弧度 θ','Radians per step',.1,1.5,1,.1);
   const m=a+both,n=b+both,x=151,y=113,z=Math.cos((n-m)*w);
   title=T('两根指针一起转','Rotate both pointers together');
   svg+=circle(x,y,86,'#242342',line,1.5)+ln(53,y,249,y)+ln(x,14,x,212);
   for(let i=0;i<12;i++)svg+=circle(x+86*Math.cos(i*Math.PI/6),y+86*Math.sin(i*Math.PI/6),2.5,line);
   for(let [r,t,col] of [[80,m*w,blue],[63,n*w,coral]])svg+=arrow(x,y,x+r*Math.cos(t),y-r*Math.sin(t),col,4);
   svg+=circle(x,y,4,ink)+txt(425,47,'Q   ·   '+m+' × '+w+' rad',blue,17)+txt(425,79,'K   ·   '+n+' × '+w+' rad',coral,17)+txt(425,132,'Q · K  =  '+z.toFixed(4),ink,23)+ln(310,165,540,165,line,5)+circle(425+115*z,165,8,teal)+txt(310,193,'−1')+txt(425,193,'0')+txt(540,193,'1');
   read=T('位置差','Position gap')+' = '+(n-m)+'    ·    Δθ = '+f((n-m)*w)+' rad';
   desc=T('把共同平移调到 3。两个位置变成 5 和 6，点积保持不变。再把原始键位置改为 4，观察两根指针的夹角。','Set the common shift to 3. Positions become 5 and 6 with the same dot product. Now change the initial key to 4 and watch the angle.');
 }else if(id==='F73'){
   let j=c('追踪位置','Track position',0,2,2),d=c('查看第几层','Inspect layer',1,2,1);
   title=T('三行输入走过两个解码器块','Three rows through two decoder blocks');
   for(let [x,l] of [[53,'ID'],[174,'Embed'],[302,'Block 1'],[429,'Block 2'],[547,'Logits']])svg+=txt(x,26,l,ink,15);
   for(let i=0;i<3;i++){
     let y=42+i*48;
     svg+= '<g data-row="'+i+'">'+box(9,y,87,['I','like','tea'][i],i===j?peach:cloud)+box(128,y,90,'1 × 8',i<=j?mint:cloud)+box(255,y,94,'1 × 8',i===j&&d===1?peach:i<=j?mint:cloud)+box(382,y,94,'1 × 8',i===j&&d===2?peach:i<=j?mint:cloud)+box(508,y,79,'1 × 11',i===j?peach:cloud)+'</g>';
     for(let x of [99,221,352,479])svg+=arrow(x,y+19,x+24,y+19,i<=j?teal:line,1.7)
   }
   svg+=txt(302,210,T('每层  ·  2 个头 × 4 维    /    前馈 8 → 32 → 8','Each block  ·  2 heads × 4    /    FFN 8 → 32 → 8'),blue,15);
   read='Block '+d+'     ·     Q['+j+']  →  '+['I','like','tea'].slice(0,j+1).join(' · ');
   desc=T('这里用随机初始化的形状对照，前馈层宽 32。图 12.1 的训练模型另用两路各 16 维的门控投影。橙色标出所选位置，绿色标出这一行可以读取的输入。新增一个词时，前面的行不能看见它。','This shape check has a 32-wide feed-forward layer. The trained model in Figure 12.1 uses two gated projections of width 16. Orange marks the selected row. Green shows the inputs it may read. Appending a token must not expose it to earlier rows.');
 }else if(id==='F76'){
   let d=2**c('头宽的二次幂指数','log₂ of head width',0,10,6),on=c('缩放开关','Use scaling',0,1,1);
   title=T('固定相对分数，改变头宽','Fix relative scores and vary head width');
   let y=[1,.5,0,-.5].map(x=>x*(on?1:Math.sqrt(d)));let pr=S(y);
   bars(['K₀','K₁','K₂','K₃'],pr);read='d = '+d+'    ·    max p = '+pr[0].toFixed(4);
   desc=T('构造分数 [1, 0.5, 0, −0.5] 乘以头宽的平方根。关闭缩放后观察概率如何集中。这里用手设分数演示。','Start with [1, 0.5, 0, −0.5] times the square root of head width. Disable scaling to see the probabilities concentrate. These are illustrative scores.');
 }else
 if(id==='F25'||id==='F26'){
 let x=c('输入 x','Input x',-5,5,1,.1),mode=id==='F26'?2:c('0 为 sigmoid，1 为 tanh','0 sigmoid, 1 tanh',0,1,0);
 let fn=u=>mode===2?Math.max(0,u):mode?Math.tanh(u):1/(1+Math.exp(-u)),der=u=>mode===2?Number(u>0):mode?1-fn(u)**2:fn(u)*(1-fn(u)),X=u=>225+38*u,Y=y=>mode===2?185-32*y:113-86*y;
 title=T('输出和局部梯度','Output and local derivative');
 svg+=ln(22,Y(0),430,Y(0))+ln(225,10,225,210)+ln(X(x),10,X(x),210,line,1,'3 4');
 for (let [func,col,name,j] of [[fn,blue,'f(x)',0],[der,coral,'f′(x)',1]])svg+=path(seq(301).map(i=>[X(i/30-5),Y(func(i/30-5))]),col)+circle(X(x),Y(func(x)),5,col)+txt(516,83+j*46,name+' = '+f(func(x)),col,15);
 svg+=txt(35,217,'−5')+txt(415,217,'5'); read='x = '+x+'    ·    dy/dx = '+f(der(x));
 desc=mode===2?T('零点采用 PyTorch 反向传播的约定值 0。','At zero this uses PyTorch’s backward convention of 0.'):T('橙色曲线越接近零，这一层传给输入的梯度越小。','As the orange curve approaches zero, less gradient reaches the input.');
 }else if(id==='F30'){
 let g=c('各层局部导数','Derivative per layer',0,2,.8,.05),n=c('层数','Layers',1,24,10);
 title=T('单位上游梯度经过多层','A unit gradient through repeated layers');
 bars(['0',String(Math.ceil(n/2)),String(n)],[1,g**Math.ceil(n/2),g**n]);read=g+' ^ '+n+' = '+(g**n).toPrecision(4);desc=T('横条长度代表同一标量路径上回传到该深度的梯度。','Bar length shows the gradient along one scalar path at each depth.');
 }else if(id==='F77'){
   let p=c('首项权重','First weight',.05,.95,.75,.05),v=c('第二个值','Second value',-10,10,6)
   let g=[p,(1-p)*v]
   title=T('最高权重与最大贡献','Largest weight and largest contribution')
   bars(['w₁','w₂','w₁ v₁','w₂ v₂'],[p,1-p,...g])
   read='V = [1, '+v+']    ·    y = '+f(g[0])+' + ('+f(g[1])+') = '+f(sum(g))
   desc=T('比较最后两项的绝对值。当首项权重为 0.75 时，第二个值超过 3，次高权重就能带来更大的贡献。把第二个值改成 −3，观察相消。','Compare the absolute values of the last two terms. At a first weight of 0.75 the smaller weight contributes more if the second value exceeds 3. Set that value to −3 to cancel the terms.')
 }else if(['F78','F79'].includes(id)){
 const raw=c('第三个分数','Third score',-4,8,4,.25),valid=c('可见键数','Visible keys',0,3,id==='F79'?0:2),val=c('第二个值','Second value',-4,12,6);
 let scores=[1,0,raw],mask=a=>a.map((s,i)=>i<valid?s:0),bad=mask(S(scores)),w=valid?mask(S(scores.map((x,i)=>i<valid?x:-Infinity))):[0,0,0],m=w.map((x,i)=>x*[1,val,2][i]);
 title=id==='F79'?T('整行不可读时的返回约定','The fully masked row'):T('先遮挡，再归一化','Mask before normalization');
 ['score','late mask','weight','weight × V'].forEach((l,i)=>{svg+=txt(144,42+i*51,l,ink,16,600,'end');[scores,bad,w,m][i].forEach((a,j)=>svg+=box(163+j*138,17+i*51,125,f(a),j>=valid?cloud:i===1?peach:mint))});
 read=T('后遮挡权重和','Late mask sum')+' = '+f(sum(bad))+'    ·    '+T('正确输出','Output')+' = '+f(sum(m));
 desc=T('V 取 [1, v₂, 2]。不可见项涂灰。这里约定整行不可见时输出为零。','V is [1, v₂, 2]. Gray keys are hidden. A fully masked row explicitly returns zero here.');
 }else if(id==='F97'){
 let a=c('第一批平均损失','First mean NLL',0,5,1,.1),b=c('第二批平均损失','Second mean NLL',0,5,3,.1),m=(3*a+2*b)/5;
 title=T('按移位后的有效标签加权','Weight by valid shifted targets');
 bars(['batch 1 × 3','batch 2 × 2','total NLL'],[3*a,2*b,5*m]);read='PPL = exp('+f(m)+') = '+f(Math.exp(m));desc=T('两批各有 3 和 2 个目标。先加总负对数似然，除以 5，最后只取一次指数。','Batches contain 3 and 2 targets. Sum negative log-likelihood, divide by 5 and exponentiate once.');
 }else if(id==='F125'){
  let x=c('第一项','First component',-4,4,3),b=c('第二行系数','Second output coefficient',-4,4,2),m=2*x-1
  title=T('沿一个方向更新两个分量','Two coordinates along a single direction')
  bars(['x Aᵀ','Δy₁','Δy₂'],[m,m,b*m])
  read='x = ['+x+', 1, 1]    ·    Δy = ['+m+', '+(b*m)+']'
  desc=T('先按 [2, −1, 0] 压成一个数，再沿 [1, b] 展开。固定 b 时，无论输入如何改变，增量都只沿这一个方向。','Project onto [2, −1, 0] and expand the scalar along [1, b]. At fixed b, the update stays along this direction for any input.')
 }else if(id==='F127'){
  let n=c('输入宽度','Input width',1,24,8),m=c('输出宽度','Output width',1,16,4),r=c('中间宽度','Rank bound',1,8,2)
  title=T('何时不再节省参数？','When do the adapters stop saving weights?')
  bars(['W','A','B','A + B count'],[n*m,n*r,m*r,(n+m)*r])
  read='r(n + m) = '+((n+m)*r)+'    ·    mn = '+(n*m)
  desc=T('比较矩阵参数个数，不计偏置。保持输入宽 8、输出宽 4，将中间宽度从 2 调到 3。','Count matrix entries, excluding biases. Keep the input width at 8 and output width at 4. Move the intermediate width from 2 to 3.')
 }else if(id==='F128'){
  let a=c('缩放参数 α','Scale α',1,12,2),delta=c('未缩放增量','Raw increment',-4,4,2)
  title=T('放大的是哪一项？','Which contribution scales with alpha?')
  bars(['base','raw Δ','scaled Δ','output'],[10,delta,delta*a/2,10+delta*a/2])
  read='r = 2    ·    y = 10 + ('+a+' / 2) × '+delta+' = '+(10+delta*a/2)
  desc=T('固定两个投影。把 α 从 2 调到 6，增量变为三倍，主干仍然给出 10。','Hold both projections fixed. Moving alpha from 2 to 6 triples the increment. The frozen path still contributes 10.')
 }else if(id==='F126'){
 let r=c('秩 r','Rank r',1,16,2),alpha=c('缩放参数 α','Alpha',1,32,4);
 title=T('主干与低秩支路','A frozen path and a low-rank branch');
 svg+=box(15,90,66,'x',cloud)+box(182,18,186,'W   24 × 16',cloud)+box(118,151,134,'A   '+r+' × 16')+box(279,151,133,'B   24 × '+r)+box(446,151,65,'× '+f(alpha/r),peach,ink,39,13)+box(535,90,48,'+');
 for(const p of [[51,88,177,38],[374,38,552,84],[55,134,114,168],[255,171,276,171],[415,171,443,171],[513,170,558,133]])svg+=arrow(...p,teal);
 svg+=txt(299,104,40*r+' / 384   =   '+(100*40*r/384).toFixed(1)+'%',blue,20);
 read='ΔW = ('+alpha+' / '+r+') BA    ·    '+T('可训练参数','Trainable parameters')+' = '+40*r;
 desc=T('用列向量。冻结矩阵有 384 个权重。秩足够高时，支路参数甚至会超过原矩阵。','With column vectors, the frozen matrix has 384 weights. At high rank the adapters can exceed this count.');
 }else if(id==='F150'){
  let b=c('β','β',.1,2,1,.1),share=c('两侧都接入同一计算图','Differentiate through both copies',0,1,0)
  title=T('参考分支需要截断梯度','Stop the gradient through the reference')
  bars(['chosen','rejected'],share?[0,0]:[-b/2,b/2])
  read='Δ = 0    ·    L = ln 2'
  desc=T('两条路径初值相同。柱长表示对两项策略对数概率的偏导。让同一个变量在差的两侧都参与反传，梯度就会抵消。','Both branches start at the same values. Bars give derivatives with respect to policy log probabilities. Letting the same variable receive gradients through both sides of the difference cancels them.')
 }else if(id==='F151'){
  let b=c('β','β',.1,3,1,.1),m=c('相对分差','Relative margin',-3,3,1,.1)
  title=T('改变 β 时，损失斜率怎样变化？','How beta changes the loss slope')
  let slope=v=>-v/(1+Math.exp(v*m))
  bars(['β / 2','β','2β'],[slope(b/2),slope(b),slope(2*b)])
  read='Δ = '+m+'    ·    ∂L/∂Δ = '+f(slope(b))
  desc=T('每根柱是对应尺度下的损失斜率。先取分差 0，再取正分差。斜率的绝对值还会随 β 成比例放大吗？','Each bar is the loss slope at one scale. Compare zero and positive margins. Does the magnitude still rise in proportion to beta?')
 }else if(id==='F148'){
 let margin=c('策略偏好差减参考偏好差','Policy minus reference margin',-4,4,0,.1),b=c('β','β',.1,2,.6,.1),x=b*margin;
 title=T('相对分差与偏好损失','Relative margin and preference loss');
 bars(['Δ','loss','∂loss / ∂Δ'],[margin,Math.log1p(Math.exp(-x)),-b/(1+Math.exp(x))]);read='βΔ = '+f(x)+'    ·    σ(βΔ) = '+f(1/(1+Math.exp(-x)));
 desc=T('偏好差用两条回答的对数概率相减。Δ 为零时，标准 DPO 损失等于 ln 2，斜率是 −β/2。','Subtract rejected from chosen log probability. At zero relative margin, standard DPO has loss ln 2 and slope −β/2.');
 }else if(id==='F161'){
 let r=c('概率比','Probability ratio',0,2,1.4,.05),a=c('优势','Advantage',-2,2,1,.25),p=Math.min(1.2,Math.max(.8,r));
 title=T('同一截断区间，两种优势符号','One clip range, two advantage signs');bars(['rA','clip(r) A','min'],[r*a,p*a,Math.min(r*a,p*a)]);read='ε = 0.2    ·    '+T('最小化的损失','Loss to minimize')+' = '+f(-Math.min(r*a,p*a));desc=T('先乘优势，再取两项中较小的一项。','Multiply by advantage before taking the smaller objective.');
 }else if(id==='F166'||id==='F167'){
 let r=c('第三条奖励','Third reward',-1,4,id==='F166'?3:1,.25),z=[1,1,r],mu=sum(z)/3,sd=Math.sqrt(sum(z.map(y=>(y-mu)**2))/3);
 title=T('组内中心化与缩放','Center and scale within one group');bars(['A₁','A₂','A₃'],z.map(y=>sd?(y-mu)/sd:0));read='μ = '+f(mu)+'    ·    σ = '+f(sd);
 desc=T('奖励为 [1, 1, r]，使用总体标准差。零方差时优势置零，独立正则项仍可产生梯度。','Rewards are [1, 1, r]. Use population SD and zero advantages at zero variance. Separate regularizers can still have gradients.');
 }else if(id==='F194'){
 let n=c('调用次数','Calls',1,8,4);
 title=T('相同的计算深度，不同的参数量','Equal depth, different parameter counts');
 for(let j=0;j<2;j++){svg+=txt(90,75+j*92,j?'Wᵢ':'W');for(let i=0;i<n;i++)svg+=box(122+i*58,50+92*j,48,j?'W'+(i+1):'W',j?peach:mint)}
 read=T('独立参数组数','Distinct parameter sets')+'   1   /   '+n;desc=T('上方每次都读同一份参数。下方起点可以相同，更新后允许走向不同的值。','Top calls share weights. The copies below may start equal and diverge under optimization.');
 }else if(id==='F212'){
 let side=c('0 图找文，1 文找图','0 image query, 1 text query',0,1,0);title=T('两个方向的目标分布','Targets in each direction');
 let a=side?[[1,0],[1,0],[0,1]]:[[.5,.5,0],[0,0,1]];
 a.forEach((r,i)=>{svg+=txt(100,76+i*61,(side?'T':'I')+(i+1));r.forEach((m,j)=>{if(!i)svg+=txt(205+j*130,31,(side?'I':'T')+(j+1));svg+=box(145+130*j,52+i*61,120,m,m?mint:cloud)})});read=T('每一行之和都是 1','Every row sums to one');desc=T('第一张图对应前两条描述。反向查找时，每条描述都只对应一张图。','Image one matches both first captions. In reverse, each caption matches one image.');
 }else if(id==='F223'){
 let a=c('累计信号保留量','Cumulative signal power',0,1,.6,.01),z=c('固定噪声 ε','Noise ε',-3,3,-.5,.1),x=.8*Math.sqrt(a),n=z*Math.sqrt(1-a);
 title=T('同一份噪声在不同时间的权重','One noise draw at different signal levels');bars(['signal','noise','x(t)'],[x,n,x+n]);read='x₀ = 0.8   ·   x(t) = '+f(n+x);desc=T('信号和噪声系数分别开平方。滑块两端只剩其中一项。','Take the square root of each power. At either end only one term remains.');
 }else if(id==='F246'){
 let y=c('末项分数','Last score',0,10,5,.1),a=128*Math.exp(-y);title=T('换参考最大值时同步缩放分母','Rescale the running denominator');
 bars(['old × scale','new','sum'],[a,1,1+a]);read='p(last) = '+f(1/(1+a))+'   ·   '+T('漏掉重标时','Without rescaling')+' = '+f(1/129);desc=T('前 128 项分数都是 0。第 129 项刷新最大值，旧分母要乘 exp(−s)。','The first 128 scores are zero. When score 129 sets a new maximum, multiply the old denominator by exp(−s).');
 }else if(id==='F261'){
  let found=c('找回唯一正例','Find the one positive',0,1,0),fp=c('误报次数','False positives',0,10,0)
  title=T('总准确率怎样掩盖漏报','A missed positive behind high accuracy')
  bars(['accuracy (%)','recall (%)'],[99-fp+found,100*found])
  read='TP = '+found+'    ·    FP = '+fp+'    ·    FN = '+(1-found)+'    ·    TN = '+(99-fp)
  desc=T('100 个样本中只有 1 个正例。先全部判负，再找回正例并误报两次。准确率降低，召回率却从零升到百分之百。','There is one positive among 100 examples. Start with all negatives. Find the positive at a cost of two false alarms. Accuracy falls while recall rises from zero to 100%.')
 }else if(id==='F262'){
 let t=c('阈值','Threshold',0,1,.8,.01),a=[.1,.25,.4,.8,.85,.9],z=[0,0,1,0,1,0],n=[0,0,0,0];a.forEach((y,i)=>n[(y>=t?0:2)+(z[i]?0:1)]++);
 title=T('阈值沿着六个样本移动','Move a threshold across six scores');bars(['TP','FP','FN','TN'],n);read='Recall = '+f(n[0]/2)+'   ·   Precision = '+(n[0]+n[1]?f(n[0]/(n[0]+n[1])):'—');desc=T('0.4 和 0.85 是正例，0.1、0.25、0.8 和 0.9 是负例。等于阈值也算预测为正。','Positives score 0.4 and 0.85. Negatives score 0.1, 0.25, 0.8 and 0.9. Equality counts as positive.');
 }else if(id==='F50'&&data===true)return art('batch',lang,v);
 else if(id==='F24'){
  let u=c('第一项','First bit',0,1,1),v=c('第二项','Second bit',0,1,0)
  title=T('把异或拆成两路','Split XOR into two paths')
  let x=Math.max(0,u-v),y=Math.max(0,v-u)
  svg+=box(10,89,100,'['+u+', '+v+']')+box(176,32,220,'ReLU(a−b) = '+x)+box(176,146,220,'ReLU(b−a) = '+y)+box(475,89,108,'Σ = '+(x+y),peach)
  for(let dy of [50,164])svg+=arrow(110,108,169,dy,blue)+arrow(399,dy,470,108,teal)
  read='XOR = '+(x+y);desc=T('两路最多只有一路非零。','At most one branch is positive.')
 }else if(id==='F13'){
  let i=c('平面 i','Plane i',0,1,1),j=c('行 j','Row j',0,3,2),k=c('列 k','Column k',0,1,1),offset=4+12*i+j+4*k
  title=T('带起点偏移的视图','A view with nonzero offset')
  for(let v=0;v<24;v++){let x=30+(v%6)*90,y=10+51*Math.floor(v/6);svg+=box(x,y,82,v,offset===v?peach:v%12<4?cloud:mint)}
  read='4 + 12 × '+i+' + '+j+' + 4 × '+k+' = '+offset;desc=T('灰色位置被切掉。按原存储顺序排格。','Storage order. Grey entries are outside the slice.')
 }else if(id==='F16'){
  let r=c('目标行数','Target rows',1,8,2);title=T('共享一行还是复制','Sharing a row versus copying it')
  bars(['expand','repeat'],[12,12*r]);read='3 × 4 B × '+r+' = '+(12*r)+' B';desc=T('FP32 偏置三个数。expand 使用行步幅 0。','Three FP32 bias entries. The expanded view has row stride zero.')
 }else if(id==='F42'){
  let p=c('P 的第一项','P, first mass',.01,.99,.8,.01),q=c('Q 的第一项','Q, first mass',.01,.99,.5,.01)
  const kl=(a,b)=>a*Math.log(a/b)+(1-a)*Math.log((1-a)/(1-b))
  title=T('同一对分布，交换方向','Swap the direction of KL');bars(['P → Q','Q → P'],[kl(p,q),kl(q,p)])
  read='P = ['+f(p)+', '+f(1-p)+']   Q = ['+f(q)+', '+f(1-q)+']';desc=T('自然对数。把 P 调到 0.9 复算练习。','Natural logs. Set P to 0.9 to reproduce the exercise.')
 }else if(id==='F21'){
  let w=c('权重 w','Weight w',-3,4,2,.25),a=c('直连系数 a','Direct coefficient a',0,4,1)
  title=T('两条回传路径','Two backward paths');bars(['2w','a','2w + a'],[2*w,a,2*w+a])
  read='L = w² + '+a+'w = '+f(w*w+a*w)+'   ·   dL/dw = '+f(2*w+a)
  desc=T('把系数从 1 改成 3，比较正文和练习。','Move a from 1 to 3 to compare the chapter and the exercise.')
 }else if(id==='F47'){
  let b=c('一阶衰减','First decay',.5,.99,.9,.01),d=c('二阶衰减','Second decay',.5,.999,.999,.001),n=c('步数','Steps',1,50,1)
  title=T('恒定正梯度下的步长倍数','Step multiplier under constant positive gradients')
  bars(['raw','corrected'],[(1-b**n)/Math.sqrt(1-d**n),1]);read='(1 − β₁ᵗ) / √(1 − β₂ᵗ)';desc=T('初值为零，忽略 ε。','Moments start at zero. Ignore epsilon.')
 }else if(id==='F49'){
  let w=c('初值','Initial weight',.5,3,1,.1),l=c('衰减系数','Decay',0,.5,.1,.05)
  title=T('零数据梯度下的第一步','First step with zero data gradient')
  bars(['start','Adam + L2','AdamW'],[w,l?w-.1:w,w*(1-.1*l)]);read='η = 0.1   ·   λw = '+f(l*w);desc=T('梯度显式为零。Adam 对非零项忽略 ε，AdamW 直接衰减。','Explicit zero gradient. Ignore epsilon for nonzero Adam moments. AdamW decays directly.')
 }else if(id==='F56'){
  let a=c('甲的目标数','Targets A',1,12,4),b=c('乙的目标数','Targets B',1,12,2),u=c('甲梯度','Gradient A',-5,10,-1),v=c('乙梯度','Gradient B',-5,10,-4)
  title=T('按目标数加权','Weight by valid targets')
  bars(['A','B','weighted','equal'],[u,v,(a*u+b*v)/(a+b),(u+v)/2]);read='('+a+' × '+u+' + '+b+' × '+v+') / '+(a+b)+' = '+f((a*u+b*v)/(a+b));desc=T('移动批量，下面两个平均数中只有一个跟着变。','Only one of the two means follows changes in batch size.')
 }else if(id==='F115'){
  let n=c('在 1 上加几份 1/1024','Units above one',0,20,1),b=Math.round(n/8)
  if(n%8===4&&b%2)b--
  title=T('舍入后还剩几份','Surviving increments after rounding');bars(['FP16','BF16'],[n,b*8]);read='FP16 = '+(1+n/1024)+'   ·   BF16 = '+(1+b/128);desc=T('这一段内按最近偶数舍入，柱长单位为 1/1024。','Round to nearest, ties to even. Bars use units of 1/1024.')
 }else if(id==='F60'){
  let t=c('已验证次数','Validation round',1,4,4),p=c('耐心','Patience',1,3,2),n=Math.min(t,2+p),a=[.8,.5,.7,.9].slice(0,n),j=a.indexOf(Math.min(...a))
  title=T('保留最好的参数快照','Retain the best snapshot')
  bars(a.map((_,i)=>'v'+(i+1)),a);read='best = v'+(j+1)+'   ·   '+(n===p+2?T('停止','stop'):T('继续','continue'));desc=T('允许连续 p 次没有改善，达到 p 次即停止。','Stop after p consecutive rounds without improvement.')
 }else if(id==='F63'){
  let n=c('读取多少个字符','Code points read',1,6,6),s='北京 AI！'.slice(0,n)
  title=T('同一前缀的三种长度','Three lengths of one prefix');bars(['tokens','code points','UTF-8 bytes'],[s.match(/北京|[A-Z]+|./gu).length,n,new TextEncoder().encode(s).length]);read='“'+s+'”';desc=T('把北京合为一词，连续大写字母合为一词，其他字符各占一项。','Group the first two Chinese characters as one token when both are present. Group consecutive capital letters. Other characters stand alone.')
 }else if(id==='F88'){
  let v=c('词表行数','Vocabulary',2,32,5),d=c('向量宽度','Width',1,16,3)
  title=T('两条路径共用一张表','Sharing one table across two paths');bars(['untied','tied'],[2*v*d,v*d]);read='Δ = '+v+' × '+d+' = '+v*d;desc=T('只数权重，不计偏置。','Count weights alone, excluding biases.')
 }else if(id==='F181'){
  let r=c('压缩倍率','Scale',1,8,4),w=c('角频率','Frequency',.1,2,1,.1)
  title=T('展开相位差','Unwrapped phase differences');bars(['near','near / r','far','far / r'],[w,w/r,8*w,8*w/r]);read='ωΔ / r   ·   Δ ∈ {1,8}';desc=T('远近距离都被压缩到原来的 1/r。','Both distances shrink by the same factor.')
 }else if(id==='F106'){
  let p=c('累计门槛','Cutoff',.01,1,.75,.01),a=[.5,.75,.875,1],i=a.findIndex(x=>x>=p)
  title=T('在哪一步达到门槛','Crossing the cumulative cutoff')
  bars(['1','2','3','4'],a);read='k = '+(i+1)+'   ·   Σp = '+a[i];desc=T('条长表示累计概率。把门槛从 0.75 移到 0.76。','Bars are cumulative probabilities. Move from 0.75 to 0.76.')
 }else if(id==='F101'){
  let n=c('已消费词数','Tokens consumed',2,4,2)
  title=T('输出与已处理前缀','Predictions and consumed prefix')
  for(let i=0;i<5;i++)svg+=box(30+i*109,70,94,'rain.'[i],i===n?peach:i<n?mint:cloud,ink,76,24)
  read='KV = '+n+'    ·    next = '+'rain.'[n];desc=T('绿色已经写入缓存。橙色刚被预测。','Mint tokens have entered the cache. Orange was just predicted.')
 }else if(id==='F177'){
  let h=2**c('查询头数的二次幂指数','log₂ query heads',1,4,2)
  title=T('查询头共用哪些键值','Sharing KV across query heads');bars(['MQA','GQA-2','MHA'],[1,2,h]);read='GQA → ['+seq(h).map(i=>Math.floor(2*i/h)).join(',')+']';desc=T('柱长是需要保存的键值头数。','Bars show KV heads stored per token.')
 }else if(id==='F182'){
  let w=c('窗口宽度','Window',1,7,3)
  title=T('堆叠后能看多远','Reach after stacking layers')
  for(let l=0;l<4;l++){
   svg+=txt(48,43+l*51,'L'+l)
   for(let j=0;j<7;j++)svg+=box(82+72*j,18+l*51,66,j,j>=6-l*(w-1)?mint:cloud)
  }
  read='L3 → ['+Math.max(0,6-3*(w-1))+', 6]';desc=T('每层向左多走 W−1 格，不能越过句首。','Reach grows by W−1 per layer, bounded by the start.')
 }
 else if(id==='F185'){
  let e=c('可选专家','Optional experts',2,12,4),n=c('隐层宽度','Inner width',2,16,6)
  let E=8*n,S=E+4*e;title=T('一行经过多少参数','Parameters used by one row');bars(['top-1','top-2','total'],[S+E,S+2*E,S+e*E])
  read='E = '+E+'    ·    S = '+S;desc=T('共享部分包含一个常开专家和一个 4×专家数的路由器。','One always-on expert and a four-input router form the shared part.')
 }else if(id==='F188'){
  let n=c('每位专家容量','Capacity per expert',1,5,2),retry=c('立即尝试另一位','Try fallback',0,1,1)
  let a=[0,0],r=[0,0,0],path=[]
  for(let x of [0,0,0,0,1]){let i=a[x]<n?x:retry&&a[1-x]<n?1-x:-1;if(i>=0)a[i]++;r[i<0?2:i===x?0:1]++;path.push(i<0?'×':i)}
  title=T('先到的词先占位','First arrivals take capacity');bars(['first','fallback','drop'],r)
  read='[0, 0, 0, 0, 1] → ['+path.join(', ')+']';desc=T('观察立即改派是否挤掉最后一个词。','Check whether early fallback displaces the last token.')
 }else if(id==='F190'||id==='F191'){
  let a=c('保留系数 a','Retention a',-1,1,.5,.05),b=id==='F190'?1:2,h=0,x=id==='F190'?[2,0,1]:[1,0,0,0]
  let y=x.map(z=>h=a*h+b*z);title=T('递推与脉冲响应','Recurrence and impulse response')
  bars(x.map((_,i)=>'t'+(i+1)),id==='F190'?y:y.map(z=>3*z))
  read='h(t) = '+a+' h(t−1) + '+b+' x(t)    ·    x = ['+x+']';desc=id==='F190'?T('柱长为状态 h，起点为 0。','Bars show state h starting at zero.'):T('柱长为输出 3h，首项为 6。','Bars show 3h. The first output is six.')
 }else if(id==='F192'){
  let p=c('第二步的保留率','Retention at step two',0,1,.1,.05)
  title=T('改变一个标记后，差异能传多远','How long one marker matters')
  let d=5*(.9-p);bars(['t1','t2','t3','t4'],[0,d,d/2,d/4]);read='Δh₂ = 5 × (0.9 − '+p+')'
  desc=T('第一步得到 5，第二步输入 0，此后每一步保留一半差值。0 和 1 为极限。','Start at five. Step two reads zero. Later steps retain half the difference. Zero and one are limits.')
 }else if(id==='F145'){
  let r=c('学习率','Learning rate',0,3,1,.1);title=T('两侧各移动半步','Both scores move')
  bars(['before','after'],[.5,1/(1+Math.exp(-r))]);read='s⁺ = '+f(.5*r)+'    ·    s⁻ = '+f(-.5*r);desc=T('两分起初都是 0。柱长为第一项胜出的预测概率。','Both scores start at zero. Bars show the predicted chance of the first winning.')
 }else if(id==='F155'){
  let d=c('折扣 γ','Discount',0,1,.5,.05),e=c('终点奖励','Terminal reward',-4,6,4)
  title=T('奖励怎样回到第一步','How terminal reward reaches step one');bars(['t0','t1','EOS','PAD'],[d*d*e,d*e,e,0]);read='G₀ = γ² × '+e+' = '+f(d*d*e);desc=T('填充不参与递推。','Padding takes no part in the recurrence.')
 }else if(id==='F174'){
  let x=c('第一题通过数','Successes A',0,4,1),y=c('第二题通过数','Successes B',0,4,3)
  let g=(n,k)=>1-seq(k).reduce((z,i)=>z*Math.max(0,(4-n-i)/(4-i)),1)
  title=T('先按题计算，再对两题平均','Compute within each problem, then average')
  bars(['pass@1','pass@2','pass@3','pass@4'],[1,2,3,4].map(k=>(g(x,k)+g(y,k))/2));read='n = 4    ·    c = ['+x+', '+y+']';desc=T('从四次尝试中无放回地选 k 次。','Select k of four attempts without replacement.')
 }else if(id==='F202'){
  let s=c('第一层步幅','First stride',1,4,2),w=c('卷积核宽度','Kernel width',1,7,3)
  title=T('沿输入追踪两层卷积','Trace two convolutions back to input')
  bars(['input','conv1','conv2'],[1,w,w+s*(w-1)]);read='R₂ = '+w+' + '+s+' × '+(w-1);desc=T('计算覆盖跨度。步幅太大时，中间可能有空隙。','This is a span. A large stride can leave holes.')
 }else if(id==='F214'){
  let a=c('明暗振幅','Brightness',0,.5,.3,.01),b=c('棋盘振幅','Checkerboard',0,.5,.1,.01)
  title=T('保留能量最大的方向','Retain the highest-energy direction')
  bars(['mean','rank 1','rank 2'],[a*a+b*b,Math.min(a*a,b*b),0]);read='MSE₀ = '+f(a*a+b*b);desc=T('两种正交变化，各种符号组合等频出现。','Two orthogonal changes. All sign combinations occur equally often.')
 }else if(id==='F228'){
  let t=c('温度 T','Temperature T',.5,8,2,.5)
  title=T('修正因子对梯度的影响','Effect of the correction factor')
  bars(['raw','scaled'],[1,t*t]);read='× T² = '+f(t*t);desc=T('固定同一温度，比较给损失乘 T² 前后。原梯度范数用 1 表示。','Compare losses at the same temperature. Set the original gradient norm to one unit.')
 }else if(id==='F233'){
  let n=c('非零项数','Nonzero entries',0,1024,512,8)
  title=T('索引也要占空间','Indices also take space');bars(['dense','COO','CSR'],[4096,20*n,12*n+33*8])
  read='32 × 32   ·   FP32   ·   int64   ·   B';desc=T('滑动到足够稀疏，看看哪种格式先低于稠密存储。','Find the first sparse format to beat dense storage.')
 }else if(id==='F136'){
  let b=c('每组大小的二次幂指数','log₂ group size',1,7,5),w=2**b
  title=T('四位权重和分组尺度','Four-bit codes plus group scales');bars(['codes','scales','total'],[64,512/w,64+512/w])
  read='128 × 4 bit + '+128/w+' × 4 B = '+(64+512/w)+' B';desc=T('每组保存一个 FP32 尺度，不另存零点。','One FP32 scale per group. No zero point.')
 }else if(id==='F109'){
  let n=c('参数个数','Parameters',1,64,3),step=c('已更新一次','After first update',0,1,1)
  title=T('训练状态的逻辑字节','Logical training-state bytes')
  bars(['W','grad','moments'],[4*n,4*n,step*8*n]);read='FP32   ·   '+((2+2*step)*4*n)+' B';desc=T('假设梯度仍在，第一次更新才分配两份矩。忽略步号。','Gradients are present. Two moments are allocated on the first update. Omit the step counter.')
 }else if(id==='F110'){
  let x=2**c('长度的二次幂指数','log₂ length',7,13,9),m=x/512
  title=T('同一长度下的一次项和二次项','Linear and quadratic storage')
  bars(['FFN','QK'],[4*m,4*m*m]);read='L = '+x+'   ·   MiB';desc=T('两项在长度 512 时各占 4 MiB。只算指定激活。','Both take four MiB at 512. Selected activations only.')
 }else if(id==='F241'){
  let n=c('带宽 GB/s','Bandwidth GB/s',60,1800,600,60)
  title=T('单次加法的带宽上界','Bandwidth ceiling for addition')
  bars(['read A','read B','write C'],[4,4,4]);read=n+' GB/s ÷ 12 B = '+f(n/12)+' GFLOP/s';desc=T('假设两读一写都要访存，忽略其他瓶颈。','Two reads and one write in FP32. Other bottlenecks omitted.')
 }else if(id==='F247'){
  let m=c('查询块','Query tile',1,32,4),n=c('键块','Key tile',1,129,128)
  title=T('最大的临时分数块','Largest temporary score tile')
  bars(['full','tile'],[32*129,m*n]);read='32 × 129   →   '+m+' × '+n;desc=T('只数分数元素，分块没有减少配对数。','Score entries only. Tiling leaves the number of pairs unchanged.')
 }else if(id==='F249'){
  let w=c('初始权重','Initial weight',0,3,1,.1)
  title=T('两个等大批次的局部梯度','Gradients on two equal batches')
  bars(['rank 0','rank 1','DDP','full'],[5,25,15,15].map(z=>z*(w-2)));read='x = [1,2] / [3,4]    ·    y = 2x';desc=T('图中给出带符号的均方误差梯度。两个进程各有两个样本。','Signed MSE gradients with two samples per rank.')
 }else if(id==='F251'){
  let p=2**c('进程数的二次幂指数','log₂ ranks',0,3,2)
  title=T('八个参数的常驻状态','Resident state for eight parameters');bars(['DP','Z1','Z2','Z3'],[128,32+96/p,16+112/p,128/p]);read='ranks = '+p+'   ·   B';desc=T('每个权重与梯度各 2 字节，主权重和两个矩共 12 字节。','Two bytes each for weight and gradient. Master weight and both moments add twelve.')
 }else if(id==='F254'){
  let n=c('流水线段数','Stages',1,8,4),m=c('微批数','Microbatches',1,32,3)
  title=T('每个阶段有多少空闲时间','Idle share of a stage');bars(['busy','idle'],[m,n-1]);read='idle = '+f(100*(n-1)/(m+n-1))+'%';desc=T('等时长同步流水线，按一个方向的时隙数计算。','Equal-time stages. Bars count slots for one direction.')
 }else if(id==='F259'){
  let a=c('首个到达时刻','First arrival',1,200,12),b=c('第二个间隔','Second gap',1,80,7)
  title=T('从到达时刻读出延迟','From arrivals to delays');bars(['TTFT','gap 1','gap 2'],[a,4,b]);read='t = ['+[a,a+4,a+4+b].join(', ')+'] ms';desc=T('发送时刻为零。第一个间隔固定为 4 毫秒。','The request starts at zero. The first gap is fixed at four milliseconds.')
 }else if(id==='F256'){
  let n=c('A 的生成轮数','Rounds for A',1,10,4);title=T('B 完成后谁能入场','Admission after B finishes')
  bars(['fixed','continuous'],[n-1,0]);read='A = '+n+'   ·   B = 1   ·   C → t = 1';desc=T('两个槽位，C 在第二轮开始时已到达。纵向比较等待轮数。','Two slots. C is available at the start of the second round. Compare waiting rounds.')
 }else if(id==='F263'){
  let n=c('五题中答对几题','Correct out of five',0,5,3),p=c('平均信心','Mean confidence',0,1,.8,.05)
  title=T('一个分箱的偏差','One calibration bin');bars(['confidence','accuracy'],[p,n/5]);read='gap = '+f(p-n/5);desc=T('正值表示这一组过于自信。','A positive gap means overconfidence in this group.')
 }else if(id==='F270'){
  let b=c('仅 B 答对','Only B correct',0,50,8),a=c('仅 A 答对','Only A correct',0,50,7)
  title=T('另一组 100 题，按 B 减 A 计','A separate 100-item set, B minus A')
  bars(['B wins','A wins','tie'],[b,a,100-a-b]);read='B − A = '+(b-a)+' pp    ·    SE ≈ '+f(Math.sqrt((a+b)-(a-b)**2/100))+' pp';desc=T('独立同分布近似，使用经验分布的方差。增加同样多的双方胜场，观察标准误。','Approximate independent items with empirical variance. Increase both win counts equally and watch the standard error.')
 }else if(id==='F267'){
  let p=c('固定选择的位置','Always choose slot',0,2,0),s=['ABC','BCA','CAB']
  title=T('答题位置固定，内容在变','Same slot, different content')
  s.forEach((r,i)=>[...r].forEach((v,j)=>svg+=box(66+j*160,27+60*i,140,v,j===p?(v==='A'?mint:peach):cloud)))
  read='✓ = 1 / 3   ·   '+s.map(r=>r[p]).join(' → ');desc=T('字母表示原始选项身份。A 是正确内容。','Letters are original content IDs. A is correct.')
 }
 else throw Error('unknown interactive calculation '+id)
 return {title,read,desc,controls,svg:'<svg viewBox="0 0 600 228" role="img" aria-label="'+clean(title)+'">'+svg+'</svg>'};
}


// Small numerical experiments paired with individual lessons.
const notes = {
 "F03": [
  "把第一个特征加 1。两列的增量分别是 4 和 2，另一条样本的输出保持不变。",
  "Increase the first feature by one. The two outputs rise by four and two, while the other sample stays unchanged."
 ],
 "F04": [
  "两次绝对误差加起来始终是 4。把误差集中在一次预测上，比较平方项与绝对值的反应。",
  "The absolute errors sum to four. Move all the error onto one prediction and compare the two losses."
 ],
 "F08": [
  "令 w 接近 1/3，再调大 h。区间一旦跨过 ReLU 拐点，两端的差商就可能偏离当前位置的导数。",
  "Bring w close to 1/3 and increase h. If the interval crosses the ReLU kink, the secant slope can differ from the local derivative."
 ],
 "F09": [
  "每轮按从左到右的顺序逐条更新。先把学习率设为 0，再增大它，观察哪些输入最先达到误差要求。",
  "Each epoch updates one example at a time from left to right. Start with a zero learning rate, then increase it and watch which examples meet the error tolerance first."
 ],
 "F11": [
  "用当前词预测下一个词。最后一个有效词没有后继，它和填充位置的目标都记为 −100，计算损失时跳过。",
  "Each token predicts its successor. The last real token and all padding positions get the ignored target −100."
 ],
 "E74": [
  "先交换请求，再让第二层漏换。缓存形状仍然合法，但同一行在两层里对应了不同的请求。",
  "Swap the requests, then skip layer two. The shapes still match, even though the same row now refers to different requests in the two layers."
 ],
 "E73": [
  "计入一次前缀计算。无缓存时每步重投影已有位置，有缓存时每步只投影一个新位置。这里数的是位置数，不是运行时间。",
  "Both counts include the initial prefix pass. A cached step projects just one new position. The bars count projected positions, not elapsed time."
 ],
 "E75": [
  "删掉一个请求并倒序排列余下请求。索引指向原批次中的行，所有层的键和值都要按相同顺序取出。",
  "Remove one request and reverse the survivors. The indices address rows in the original batch and must be applied to keys and values at every layer."
 ],
 "E04": [
  "开启重复申请后，有一个词已经有编号。新编号从原词表末尾接着排，旧编号保持不变。",
  "With repetition enabled, one request already has an ID. Append only new IDs after the existing vocabulary."
 ],
 "E02": [
  "每个输出有三个权重和一个偏置。图中按字节计数，未计入文件头、梯度和优化器状态。",
  "Each output needs three weights and one bias. Byte counts exclude file headers, gradients and optimizer state."
 ],
 "E03": [
  "新表的首尾映射到原坐标 0 和 2。中间坐标落在两个整数之间时，按距离对相邻两项加权。",
  "The new endpoints map to source coordinates 0 and 2. Fractional coordinates interpolate between the two nearest entries."
 ],
 "E53": [
  "每批共 8 个位置。两根条都表示每秒处理量，只有第二根扣除了填充。",
  "Each batch has eight slots. Both bars report slots per second, but the second excludes padding."
 ],
 "E109": [
  "相邻帧先做后值减前值，再给第二段变化两倍权重。倒放同时改变差分的符号和顺序。",
  "Subtract each frame from its successor, then give the second change twice the weight. Reversing the clip flips the signs and the order."
 ],
 "E102": [
  "第三列没有可用位置，权重再大也分不到配额。前两列容量都用完后，继续增加预算只会增加闲置。",
  "Column three has no capacity, regardless of its weight. Once the first two columns fill up, extra budget stays unused."
 ],
 "E88": [
  "每行的正确匹配都在对角线上。把 k 从 1 调到 2，观察两个查询中有多少能找回正确图注。",
  "Correct matches lie on the diagonal. Increase k from one to two and count how many queries retrieve their paired captions."
 ],
 "E103": [
  "两条分支的同一维按 α 和 1 − α 加权相加。先试两个端点，再试等权混合。",
  "Mix corresponding coordinates with weights α and 1 − α. Check the two endpoints before trying an even split."
 ],
 "E61": [
  "收到 8 时先等一个词。后面是 5 就补发 8，是 9 就停止。输入结束时要释放未匹配的前缀。",
  "Hold 8 until the next token arrives. A 5 releases it, a 9 completes the stop sequence. Flush an unmatched prefix at end of input."
 ],
 "E60": [
  "每一批补齐到本批最长序列。按长度排序后，用逆置换把结果送回原请求。",
  "Pad each batch to its own longest sequence. After sorting by length, use the inverse permutation to return results to the original callers."
 ],
 "E63": [
  "这是一个演示用的随机数发生器。状态小于 128 时选 A，否则选 B。切回同一个种子可以重放六次抽样。",
  "This toy generator picks A below 128 and B otherwise. Returning to the same seed replays all six draws."
 ],
 "E18": [
  "只改变第二个头的查询。两个头各自归一化，最后沿特征维拼接，所以输出的第一个分量不变。",
  "Change only the second query. Each head normalizes separately, so the first coordinate of the concatenated output stays fixed."
 ],
 "E16": [
  "把填充列移到最左边。此时第一个查询没有可见的键，需要显式处理全屏蔽行。",
  "Move padding to the first column. The first query now has no visible keys, so this row needs explicit handling."
 ],
 "E15": [
  "同时平移两个分数不会改变它们的差。先减最大值能让最大指数项等于 1，避免计算大正数的指数。",
  "A shared shift preserves the score gap. Subtracting the maximum makes the largest exponential one and prevents overflow."
 ],
 "E20": [
  "只改第一个查询，比较两行权重。再改共享值的第二项，观察两路输出如何按各自的权重变化。",
  "Change the first query and compare the two weight rows. Then edit the shared second value and watch both outputs react in proportion to their weights."
 ],
 "E27": [
  "本例将当前译文值、可见译文均值和有效原文均值相加。缩短原文有效长度，观察 99 何时退出计算。",
  "This example adds the current target value, the visible target mean and the valid source mean. Shorten the source to see when 99 drops out."
 ],
 "E24": [
  "两个分量共享同一个均方根分母，第二个分量额外乘 2。把两个输入都设为零，检查 ε 的作用。",
  "Both features share one RMS denominator. The second has a gain of two. Set both inputs to zero to test the role of ε."
 ],
 "E46": [
  "反向传播需要中间值。拉大保存间隔后，未保存的值要从上一个检查点重新计算。",
  "Backpropagation needs intermediate values. Wider checkpoint spacing requires reconstructing more values from the last saved checkpoint."
 ],
 "E19": [
  "拼接后的宽度决定输出投影矩阵的行数。模型宽度固定为 24，因此输出宽度不随头数改变。",
  "Concatenated width determines the row count of the output matrix. Its output width stays fixed at the model dimension of 24."
 ],
 "E25": [
  "三行使用相同的残差输入和子层。把第二个分量调到 1，两维相等时最容易看出哪条路径保留了输入。",
  "All three variants share the residual input and sublayer. Set the second feature to one to see which paths preserve a constant input."
 ],
 "E65": [
  "三种惩罚各自作用于同一原始分数。改变出现次数，区分只看是否出现和按次数累加的规则。",
  "Each penalty acts independently on the original logit. Vary the count to distinguish a one-time adjustment from a cumulative one."
 ],
 "E66": [
  "两条路径的对数概率和分别为 −1.2 和 −1.6。各自除以长度的 α 次方后，较大者胜出。",
  "The log probability sums are −1.2 and −1.6. Divide each by its length raised to α, then select the higher result."
 ],
 "E68": [
  "每一步只允许固定格式中的一个候选。即使 A 的原始分数最高，第二步也必须选数字。",
  "Only one candidate fits each position. A has the highest raw score, but the second position requires a digit."
 ],
 "E50": [
  "每个分片持有矩阵的一行。按原行序拼接后分别与同一输入向量点乘，得到输出的两个分量。",
  "Each shard holds one matrix row. Restore the row order and take each row’s dot product with the same input vector."
 ],
 "E55": [
  "依次经历暂存、校验和发布。观察新读者何时第一次能读到版本 8。",
  "Step through staging, verification and publication. Watch for the first point at which a new reader sees version eight."
 ],
 "E52": [
  "第一个进程仅有 1 个样本且预测正确，第二个有 9 个。直接平均两个准确率会放大第一个样本的影响。",
  "The first rank has one correct example. The second has nine examples. Averaging rank accuracies gives the first example disproportionate influence."
 ],
 "E90": [
  "每个投影分量乘以同列门值。第三列用两个输入之差决定门值，试着让两者相等。",
  "Multiply each projection by its corresponding gate. The third gate depends on the difference between inputs. Try equal inputs."
 ],
 "E97": [
  "将图块的三个特征投影到与文本相同的两维，再插到两个文本向量之间。",
  "Project the three patch features to the two-dimensional text width, then insert the result between the two text vectors."
 ],
 "E101": [
  "每张图的开头和结尾各占一个位置。第二张图的起点要把第一张图的两个分隔符都算上。",
  "Each image has two boundary tokens. Include both when locating the start of the second image."
 ],
 "E105": [
  "从左到右尝试装入下一帧。剩余空间不足时另开一包，不能把一帧切成两段。",
  "Pack frames in order. If the next frame does not fit, start a new pack and keep that frame intact."
 ],
 "E107": [
  "损坏的媒体用零向量占位，并把有效标记设为 0。这样后面的图文配对不会错位。",
  "Replace the broken media item with zeros and clear its validity flag. Later image–caption pairs keep their original row indices."
 ],
 "E05": [
  "来源 B 的权重固定为 1。竖线落在分界点左侧时选 A，恰好落在分界点上时选 B。",
  "Source B has unit weight. The marker selects A strictly to the left of the boundary and B at the boundary or beyond."
 ],
 "E06": [
  "第二批再次出现 A 和 img。清空历史会重复写入这两项，空键仍然跳过。",
  "A and img recur in batch two. Resetting history emits both twice. Empty keys remain excluded."
 ],
 "E07": [
  "固定总词数为 5，保留比例至少为 0.6 的样本。比较 2 个和 3 个不同词的结果。",
  "Keep five words in total and require a distinct-word ratio of at least 0.6. Compare two unique words with three."
 ],
 "E08": [
  "取值 0 表示无命中，1 表示复核，2 表示隔离，3 表示两者同时命中。观察冲突时采用的决定。",
  "Zero means no match. One triggers review, two triggers quarantine and three triggers both. Check which action wins a conflict."
 ],
 "E17": [
  "只改变第三个值。正确的因果遮挡会让前两行保持不变，关闭遮挡后再做一次对照。",
  "Edit only the third value. Causal masking should leave the first two rows unchanged. Repeat with the mask disabled."
 ],
 "E58": [
  "灰色位置尚未进入对应阶段。预取可能领先于提交，恢复时应从第一条未提交记录读起。",
  "Dim cells have not reached the indicated stage. Prefetch can run ahead of commits. Resume at the first uncommitted record."
 ],
 "E51": [
  "按列核对各进程调用的集体通信操作。遇到顺序不一致或某一端提前结束时，记下最早分歧的位置。",
  "Compare collective operations column by column. Find the earliest different operation or premature end of a trace."
 ],
 "E41": [
  "前两个查询共享键 0，后两个共享键 1。给两个角度增加相同的量，分组和点积都保持不变。",
  "The first pair shares key zero and the second pair shares key one. Shift both angles equally to preserve the groups and dot products."
 ],
 "E83": [
  "其余值都为 1。删去中间项并重新归一化后，误差由它的权重和它与 1 的差共同决定。",
  "The other values are all one. After pruning and renormalization, error depends on both the removed weight and its value’s distance from one."
 ],
 "E84": [
  "同一个位置可能同时命中全局、窗口和步长规则。实际读取的是这些位置的并集，每个键只读一次。",
  "A position can match the global, local and stride rules together. Take their union so each key is read only once."
 ],
 "E67": [
  "第一组已经选择候选 0。第二组只扣减这个候选的得分，比较惩罚等于和略大于 0.3 时的结果。",
  "Group one chose candidate zero. Penalize only that candidate in group two. Compare a penalty of 0.3 with one just above it."
 ],
 "E70": [
  "随机数小于 0.625 时接受草稿。拒绝时从正残差归一化后的分布重抽，本例只有词 1 还有质量。",
  "Accept the draft below 0.625. Otherwise sample from the normalized positive residual. Only token one retains mass here."
 ],
 "E71": [
  "先沿条件与无条件分数的差调整 logits，再除以温度。将引导系数设为 0 时，两项概率相等。",
  "Adjust logits along the conditional minus unconditional direction, then divide by temperature. Zero guidance makes both options equally likely."
 ],
 "E69": [
  "␣ 表示前导空格。第三个词缺少这个空格，因此即使权重最大，也不能参与本次抽样。",
  "The symbol ␣ marks a leading space. The third token lacks it and cannot be sampled, despite its large weight."
 ]
};
function figure(id,lang,values){
 const T=(a,b)=>lang?b:a, E=Math.exp, L=Math.log, A=Math.abs, f=n2, N=seq;
 const locale=s=>s.includes('|')?s.split('|')[lang]:s;
 let controls=[],svg='',read='',title='',desc='';
 function ctl(s,min,max,v,step=1){
  let k=controls.length;
  v=values?.[k]??v;
  controls.push({min,max,v,step,name:locale(s)});return v;
 }
 function bars(names,nums,unit=''){
  let a=names.map(locale),lo=Math.min(0,...nums),hi=Math.max(0,...nums),w=334/(hi-lo||1),base=152-lo*w;
  svg+=ln(base,8,base,214,line,1);
  nums.forEach((v,i)=>{
   let y=11+(i+.5)*200/nums.length;
   svg+=txt(131,y+5,a[i],ink,15,550,'end')+rect(Math.min(base,base+w*v),y-10,A(w*v),20,[blue,teal,coral,'#c4b0ff','#ff9cb8'][i%5],3)+txt(588,y+5,f(v)+unit,ink,15,600,'end')
  });
 }
 function rows(...r){
  r.forEach(([label,cells,on=[]],i)=>{
   let w=458/cells.length,h=200/r.length,y=12+(i+.5)*h
   svg+=txt(107,y+5,locale(label),ink,14,550,'end')
   cells.forEach((v,j)=>{let b=on[j],l=locale(String(v)),size=Math.min(17,Math.max(10,(w-7)/(Math.max(l.length,1)*.66)));
    svg+=rect(123+j*w,y-19,w-5,39,b===2?peach:b===1?mint:b===-1?cloud:'#3e5486',3)+txt(120+(j+.5)*w,y+6,l,b===-1?'#b9b7d9':ink,size)
   })
  })
 }
 const a=(n,base=0)=>N(n).map(i=>i+base),flag=s=>ctl(s,0,1,0);
 const R=(s,r)=>{title=locale(s);read=locale(r)};
 switch(id){
 case 'F04':{let x=ctl('第一项绝对误差|First absolute error',0,4,2,.25),y=4-x;bars(['abs(e₁)','abs(e₂)','MAE','MSE'],[x,y,2,(x*x+y*y)/2]);R('总误差相同时，平方项如何变化？|Hold absolute error constant','MAE = 2    ·    MSE = '+f((x*x+y*y)/2));break}
 case 'F11':{
  let n=ctl('有效长度|Valid length',2,5,5),s=['A','B','C','D','E'];
  rows(['输入|Inputs',a(5).map(i=>i<n?s[i]:0)],['目标|Targets',a(5).map(i=>i+1<n?s[i+1]:-100),a(5).map(i=>i+1<n?1:-1)]);
  R('向前移动一个位置|Shift targets one token','N = '+n+'   →   '+(n-1)+T(' 个有效预测',' valid predictions'));break}
 case 'E12':{
  let n=ctl('回答长度|Answer tokens',1,3,1),early=flag('在模型外也左移|Shift outside the model too'),s=['P₁','P₂','A₁','A₂','A₃'].slice(0,n+2)
  let labels=s.map((word,i)=>i<2?-100:word)
  const left=x=>x.slice(1).concat(-100)
  if(early)labels=left(labels)
  let used=left(labels)
  rows(['输入|Inputs',s],['传入标签|Labels',labels,labels.map(v=>v===-100?-1:0)],['预测目标|Targets',used,used.map(v=>v===-100?-1:early?2:1)])
  R('第一项回答由谁预测？|Who predicts the first answer token?',(early?'P₁':'P₂')+' → A₁')
  desc=T('前两项是提示。模型内部会将标签左移一次。若传入前也左移，预测 A₁ 时就少看了 P₂。','The first two tokens form the prompt. The model shifts labels once. A second shift outside the model hides P₂ when predicting A₁.');break}
 case 'E74':{
   let rev=flag('交换 A 和 B|Swap A and B'),bad=flag('演示第二层漏换|Miss the second layer'),a=rev?[1,0]:[0,1],d=rev&&!bad?a:[0,1]
   rows(['请求|Request',a.map(i=>'AB'[i])],['层 1|Layer 1',a.map(i=>i?'(2,20)':'(1,10)'),[1,1]],['层 2|Layer 2',d.map(i=>i?'(4,40)':'(3,30)'),d[0]!==a[0]?[2,2]:[1,1]])
   R('回退后交换两行|Swap both rows after rollback','['+a+'] → '+(d[0]===a[0]?T('两层对齐','Layers agree'):T('第二层身份错误','Wrong owner in layer two')))
   break}
 case 'E75':{let k=ctl('移除的行|Remove row',0,2,1),rev=flag('颠倒剩余顺序|Reverse survivors'),b=[0,1,2].filter(i=>i!==k);if(rev)b.reverse();rows(['原请求|Requests',['A','B','C'],[0,1,2].map(i=>i===k?2:0)],['重排后|Reordered',b.map(i=>'ABC'[i])],['缓存行|KV rows',b.map(i=>'KV' + i),[1,1]]);R('请求和缓存使用同一个索引|Reorder requests and KV together','index_select = ['+b.join(', ')+']');break}
 case 'E73':{let n=ctl('前缀长度|Prefix length',1,12,3),m=ctl('新增步数|New steps',1,6,1);bars(['逐步重算|Recompute','复用缓存|With cache'],[n*(m+1)+m*(m+1)/2,n+m]);R('投影次数比较|Projection count','Δ = '+(n*m+m*(m-1)/2));break}
 case 'E04':{let n=ctl('申请新增词数|Requested',1,7,2),d=ctl('重复申请|Repeated request',0,1,1),k=n-d;rows(['原词表|Old IDs',[0,1]],['扩表后|New IDs',a(k+2),a(k+2).map(i=>i<2?0:1)]);R('旧编号不能移动|Preserve all old IDs','V = 2 + '+k+' = '+(k+2));break}
 case 'E02':{let n=ctl('每个参数的字节数|Bytes per parameter',1,4,2),r=ctl('输出宽度|Output width',1,8,2);bars(['W','b','合计|Total'],[r*3*n,r*n,r*4*n]);R('按张量计算纯权重大小|Raw parameter storage',r+' × (3 + 1) × '+n+' = '+(4*r*n)+' B');break}
 case 'E03':{let n=ctl('新长度|New length',2,9,5),j=a(n).map(i=>i*2/(n-1));rows(['原表|Original',[0,10,30]],['旧坐标|Source index',j.map(f)],['新表|Resized',j.map(x=>f(x<=1?10*x:10+20*(x-1))),j.map(x=>x%1?1:0)]);R('对齐两端后做线性插值|Interpolate with fixed endpoints','[0, 10, 30] → '+n);break}
 case 'E53':{let n=ctl('填充位置|Padding slots',0,8,2),t=ctl('耗时（毫秒）|Time (ms)',100,500,200,10);bars(['全部位置|All slots','有效词元|Valid tokens'],[8000/t,(8-n)*1000/t]);R('每秒处理多少个有效词元？|Useful throughput',f((8-n)*1000/t)+' tokens/s');break}
 case 'E63':{let seed=ctl('初始种子|Seed',0,255,42),s=seed,b=N(6).map(()=>s=(s*5+1)%256);rows(['状态|State',b],['结果|Draw',b.map(x=>x<128?'A':'B'),b.map(x=>x<128?1:2)]);R('相同种子重放同一串抽样|Repeat a seeded draw','x ← (5x + 1) mod 256');break}
 case 'E22':{let i=ctl('保留第一个权重|Keep weight 1',0,1,1),j=flag('保留第二个权重|Keep weight 2'),k=flag('保留残差分支|Keep branch'),v=2*i+6*j;desc=T('原权重各为一半，值为 2 和 6。保留的权重翻倍，随后保留的分支再乘 2。这里使用单位投影、零偏置和残差输入 10。','Both weights start at one half. The values are 2 and 6. Kept weights double, then a surviving branch doubles again. Use identity projection, no bias and residual input 10.');bars(['注意力输出|Attention','残差分支|Branch','加上输入|With input'],[v,2*k*v,10+2*k*v]);R('两次丢弃的保留率均为一半|Two independent masks at p = 0.5','10 + '+v+' × 2 × '+k+' = '+(10+2*k*v));break}
 case 'E24':{let x=ctl('第一维|First entry',-8,8,3),y=ctl('第二维|Second entry',-8,8,4),r=Math.sqrt((x*x+y*y)/2+1e-6);bars(['x₁','x₂','x₁ / r','2x₂ / r'],[x,y,x/r,2*y/r]);R('均方根与增益分开看|Separate RMS and gain','r = '+f(r)+'    ·    ε = 10⁻⁶');break}
 case 'E46':{let n=ctl('保存间隔|Checkpoint interval',1,4,2);let labels=['x','x²','x⁴','x⁸','x¹⁶'],kept=a(5).map(i=>!(i%n)||i===4);rows(['前向|Forward',labels],['保留|Saved',labels.map((x,i)=>kept[i]?x:'·'),kept.map(x=>x?1:-1)],['重算|Recompute',labels.map((x,i)=>!kept[i]?x:'·'),kept.map(x=>!x?2:-1)]);R('四次连续平方|Four successive squarings',T('中间值重算次数 ','Extra intermediate evaluations ')+kept.filter(x=>!x).length);break}
 case 'E32':{let s=ctl('斜率|Slope',0,1,.5,.05),n=ctl('查询位置|Query index',1,6,2),v=a(n+1).map(i=>-s*(n-i));rows(['键位置|Key',a(n+1)],['偏置|Bias',v.map(f)],['权重|Weight',S(v).map(f),v.map(()=>1)]);R('原始分数都为零时的距离惩罚|Distance penalty with equal logits','p₀ / p'+n+' = '+f(E(-s*n)));break}
 case 'E65':{let z=ctl('原始分数|Original logit',-4,4,-2,.5),n=ctl('出现次数|Count',0,6,3);bars(['原值|Original','重复|Repetition','频率|Frequency','存在|Presence'],[z,n?(z>0?z/2:z*2):z,z-.5*n,z-(n?1:0)]);R('三个策略独立应用|Three alternative penalties','θ = 2    ·    α = 0.5    ·    β = 1');break}
 case 'E66':{let a=ctl('长度惩罚 α|Length exponent α',0,2,1,.05),x=-1.2/2**a,y=-1.6/4**a;bars(['2 个词元|2 tokens','4 个词元|4 tokens'],[x,y]);R('比较长度归一化后的分数|Length-normalized path scores','argmax → '+(x>y?2:4)+T(' 个词元',' tokens'));break}
 case 'E68':{let n=ctl('生成位置|Position',1,3,2)-1;rows(['候选|Options',['A','7','EOS']],['分数|Score',[9,3,5]],['约束后|Masked',[9,3,5].map((x,i)=>i===n?x:'−∞'),a(3).map(i=>i===n?1:-1)]);R('先按格式屏蔽，再选最大值|Mask before taking the maximum','A → 7 → EOS');break}
 case 'E49':{
  let n=ctl('进程 1 的梯度|Gradient on rank 1',-8,8,4),r=ctl('学习率|Learning rate',.01,.5,.01,.01),g=(2+n)/2,step=g/(Math.abs(g)+1e-8)
  rows(['局部梯度|Local g',[2,n]],['归约均值|Mean g',[g]],['校正矩|Moments',[f(g),f(g*g)],[1,1]],['参数|Weight',[1,f(1-r*step)],[0,2]])
  R('先归约，再做第一次 Adam 更新|Average before the first Adam step','w = 1 − '+r+' × '+f(step)+' = '+f(1-r*step))
  desc=T('两个进程的梯度先取均值 g。拥有该参数的进程将初始矩置零，第一步的校正矩为 g 和 g²。让两个梯度抵消，核对参数是否保持为 1。','Average the two local gradients to get g. With zero initial moments, the owner obtains corrected moments g and g² on step one. Cancel the gradients and check that the weight stays at 1.');break}
 case 'E50':{let x=ctl('输入第一项|First entry',-4,5,2);rows(['分片 0|Shard 0',[1,2]],['分片 1|Shard 1',[3,4]],['输出|Output',[x+2,3*x+4],[1,1]]);R('拼回矩阵后再投影|Gather the rows before projection','W × ['+x+', 1]ᵀ = ['+(x+2)+', '+(3*x+4)+']ᵀ');break}
 case 'E57':{
  let v=ctl('第 10 步的模型宽度|Width at step 10',1,6,3),ok=ctl('第 10 步的摘要吻合|Digest matches at step 10',0,1,1),take=v===4&&ok
  rows(['步数|Step',[11,10,9]],['已提交|Committed',['–','✓','✓'],[2,1,1]],['摘要|Digest',['—',ok?'✓':'×','✓'],[-1,ok?1:2,1]],['宽度|Width',['—',v,4],[-1,v===4?1:2,1]])
  R('从最近的兼容版本恢复|Recover the newest compatible checkpoint',T('恢复第 ','Restore step ')+(take?10:9)+T(' 步',''))
  desc=T('此处模型宽度为 4。第 11 步尚未提交。即使第 10 步的摘要吻合，形状不合适也必须继续往前查。','The model requires width 4. Step 11 has no commit marker. Even a matching digest at step 10 cannot make an incompatible shape loadable.');break}
 case 'E55':{let v=ctl('写入阶段|Write stage',0,3,2),bad=id==='E57',r=bad?9:7;rows(['状态|Step',T(['开始','暂存','校验','替换'],['Start','Stage','Verify','Publish']),a(4).map(i=>i===v?2:i<v?0:-1)],['正式版本|Published',a(4).map(i=>i>v?'·':i<3?r:r+1)],[T('新读者','New reader'),[v===3?r+1:r],[1]]);R('未发布的候选版本不可见|A staged file is not a committed version',T('当前可读版本 ','Committed version ')+(v===3?r+1:r));break}
 case 'E52':{let v=ctl('第二张卡答对数|Correct on rank 2',0,9,3);bars(['逐卡平均|Rank mean','合并计数|Global'],[50*(1+v/9),10*(1+v)],'%');R('样本数分别为 1 和 9|Uneven batches of 1 and 9','(1 + '+v+') / 10 = '+f((1+v)/10));break}
 case 'E85':{
  let m=ctl('进程 1 的图文对数|Pairs on rank 1',1,4,1),r=ctl('进程编号|Rank',0,2,2),ns=[2,m,3],b=sum(ns.slice(0,r)),cols=a(sum(ns))
  rows(['进程|Rank',cols.map(i=>i<2?0:i<2+m?1:2)],['全局列|Column',cols,cols.map(i=>i>=b&&i<b+ns[r]?1:-1)],['正例列|Positives',a(ns[r],b),a(ns[r]).map(()=>1)])
  R('正例的列号从哪里开始？|Where do the positive columns begin?',T('正确偏移 ','Offset ')+b+'    ·    '+r+' × '+ns[r]+' = '+r*ns[r])
  desc=T('绿色部分是当前进程的正例。起始列等于它之前的真实批长之和。只有各批等长时才总能用进程号乘本地批长。','Green marks this rank’s positives. The offset is the sum of preceding unpadded batch sizes. Multiplying rank by local size works for every rank with equal batches.');break}
 case 'E86':{
  let n=ctl('匹配对的赔率|Odds for a match',1,9,3),second=ctl('第二句也匹配|Second caption matches',0,1,1),p=L(n),pos=[1,second,0],z=[p,p,-p]
  let lo=z.map((x,i)=>Math.log1p(E(pos[i]?-x:x)))
  rows(['分数|Score',z.map(f)],['匹配|Match',pos,pos.map(q=>q?1:2)],['逐对损失|Pair loss',lo.map(f)])
  R('同一张图有几条正确图注？|How many captions match the image?','L = '+f(sum(lo))+' / 1 = '+f(sum(lo)))
  desc=T('一张图、三条图注。分数不变，若把第二个正例误标为负例，损失增加多少？分母是图像数。','One image and three captions. Hold the scores fixed and change the second match to a negative. How much does the loss rise? Divide by the image count.');break}
 case 'E87':{
  let z=ctl('第二条图注的有效长度|Valid tokens in caption 2',1,6,3),w=ctl('图注系数|Caption weight',0,2,.5,.1),per=flag('按词平均|Average over tokens'),d=per?1+z:2
  let loss=(1+z)/d
  rows(['长度|Lengths',[1,z]],['损失和|Loss sums',[1,z]],['分母|Divisor',[d],[2]],['图注项|Caption loss',[f(loss)],[1]])
  R('固定每词损失，改变分母|Change the denominator at fixed token loss','ln 2 + '+w+' × '+f(loss)+' = '+f(L(2)+w*loss))
  desc=T('两对图文的检索分数都相同，检索损失为 ln 2。设每个有效词的损失为 1。切换分母时，图注总损失不变。','Two matched pairs have tied retrieval scores, giving retrieval loss ln 2. Each valid token costs 1. Switching divisors leaves the sum of caption losses unchanged.');break}
 case 'E90':{let a=ctl('第一维|First entry',0,8,2),b=ctl('第二维|Second entry',0,8,4);rows(['线性|Linear',[a,b,a+b]],['门值|Gate',[.5,.5,f(1/(1+E(b-a)))]],['输出|Output',[a/2,b/2,f((a+b)/(1+E(b-a)))],[1,1,1]]);R('门控改变投影强度|Gates scale the projection','σ('+a+' − '+b+') = '+f(1/(1+E(b-a))));break}
 case 'E91':{
  let n=ctl('图块数量|Patches',1,5,2),b=[4,...a(n,91),8],m=b.map(v=>v>10?2:1)
  rows(['输入|Input',[4,-1,8]],['展开|Expanded',b,m],['标签|Labels',b.map((v,i)=>i===b.length-1?8:-100),m],['有效位|Valid',b.map(()=>1)])
  R('图块不计损失，仍可被读取|Ignored for loss, visible in attention','T = 2 + '+n+' = '+b.length)
  desc=T('首词 4 的原始标签已经是 −100。图块也不参与损失。只有最后的 8 受到监督。','The initial token 4 was already ignored. Patches are ignored too. Only the final token 8 is a supervised target.');break}
 case 'E93':{
  let n=ctl('图像 A 长度|Image A length',1,5,2),rev=flag('交换图片|Swap images'),x=a(n,1).map(i=>'A'+i),y=['B1','B2','B3']
  let b=[0,...rev?y:x,...rev?x:y,7]
  rows(['输入|Input',[0,-1,-1,7]],['位置|Position',a(b.length)],['展开|Expanded',b,b.map(q=>typeof q==='number'?0:q[0]==='A'?1:2)],['有效位|Valid',b.map(()=>1)])
  R('零号词也占一个位置|Token zero occupies a real slot','T = '+b.length+'   ·   '+T('第二张图起点 ','Second image starts at ')+(1+(rev?3:n)))
  desc=T('显式给出有效位，保留词元 0。交换图片只能改变分段起点和内容，不能改变总长度。','Explicit validity preserves token 0. Swapping images may move their boundary and change the contents, but must preserve total length.');break}
 case 'E97':{let c=ctl('图块第三维|Third entry',-3,5,1);rows(['原图块|Patch',[2,3,c]],['投影|Projection',[2+c,3-c],[1,1]],['序列|Sequence',['[1, 0]','['+(2+c)+', '+(3-c)+']','[0, 1]'],[0,1,0]]);R('把视觉向量插入文本|Insert the visual vector','[a + c, b − c]');break}
 case 'E101':{let n=ctl('第一张图的长度|First image length',1,5,2),v=['S',...a(n,4),'E','S',9,'E'];rows(['索引|Index',a(v.length)],['内容|Content',v,v.map((_,i)=>i<n+2?1:2)]);R('两张图各有一对起止标记|Two images and their delimiters',T('第二张图的起点 ','Second start index ')+(n+2));break}
 case 'E104':{
  let n=ctl('可用帧数|Available frames',0,11,2),k=ctl('请求帧数|Requested frames',1,9,5),c=Math.min(n,k)
  let b=a(k).map(i=>i>=c?-1:c===1?Math.floor((n-1)/2):Math.floor((n-1)*i/(c-1)))
  rows(['原始帧|Original',n?a(n):['∅'],a(n).map(i=>b.includes(i)?1:-1)],['索引|Indices',b,b.map(i=>i<0?2:1)],['有效位|Valid',b.map(i=>Number(i>=0))])
  R('短视频中哪些帧是补位？|Which frames are padding?',c>1?'floor('+ (n-1)+'i / '+(c-1)+')':c?T('取中间帧，偶数时靠左','Pick the left middle frame'):T('没有可读帧','No frames to read'))
  desc=T('−1 是填充标志。先取出真实帧，再补全零帧。不能用 −1 直接索引视频。','The index −1 marks padding. Gather real frames first, then append zero frames. Never index the video with −1.');break}
 case 'E105':{let x=ctl('每包容量|Capacity',3,8,5),j=0,h=0,m=[];[3,2,3].forEach(z=>{if(h+z>x){j++;h=0}h+=z;m.push(j+1)});rows(['帧开销|Frame cost',[3,2,3]],['分包|Pack',m,m]);R('按原顺序装入完整帧|Keep frames intact','N = '+(j+1));break}
 case 'E107':{let i=ctl('损坏样本下标|Broken index',0,2,1);rows(['媒体|Media',a(3).map(k=>k===i?'[0,0]':'img'+k),a(3).map(k=>k===i?2:1)],['文本|Caption',['T0','T1','T2']],['有效|Valid',a(3).map(k=>Number(k!==i))]);R('保留占位行以免错配|Preserve row alignment','valid = 2 / 3');break}
 case 'E05':{let w=ctl('来源 A 的权重|Weight A',1,9,3),u=ctl('随机数|Uniform draw',0,.99,.75,.01),cut=w/(w+1);svg+=rect(32,80,536*cut,48,mint,0)+rect(32+536*cut,80,536*(1-cut),48,peach,0)+txt(32+268*cut,110,'A')+txt(300+268*cut,110,'B')+ln(32+536*u,45,32+536*u,155,ink,3)+txt(32+536*u,179,f(u));R('按累计权重选择数据源|Choose by cumulative mass','P(A) = '+f(cut)+'   →   '+(u<cut?'A':'B'));break}
 case 'E06':{let reset=flag('批间清空历史|Reset between batches');rows(['批次|Batch',[1,1,2,2,2,2]],['比较键|Key',['A','img','A','img','∅','B']],['写入|Emit',[1,1,reset,reset,0,1],[1,1,reset?1:2,reset?1:2,-1,1]]);R('保留第一批的历史|Retain batch history','A = gpu rack    ·    B = gpu racks    ·    N = '+(3+2*reset));break}
 case 'E07':{let k=ctl('不同词数|Distinct words',1,5,3),v=a(5).map(i=>'ABCDE'[i%k]);rows(['输入|Input',v,v.map((_,i)=>i<k?1:2)],['去重|Unique',v.slice(0,k)]);R('阈值包含等号|Inclusive threshold',k+' / 5 = '+k/5+'   →   '+(k>=3?T('保留','Keep'):T('排除','Drop')));break}
 case 'E08':{let i=ctl('规则命中情况|Rule matches',0,3,3);rows(['CHECK',[i&1?'✓':'–'],[i&1]],['HOLD',[i&2?'✓':'–'],[i&2]]);R('优先处理隔离规则|Quarantine has priority',i&2?T('隔离','Quarantine'):i&1?T('复核','Review'):T('通过','Accept'));break}
 case 'E58':{let c=ctl('已提交样本数|Committed',0,5,2);rows(['顺序|Order',[4,1,3,0,2]],['已预取|Fetched',[4,1,3,0,2],a(5).map(i=>i<Math.min(c+2,5)?0:-1)],['已提交|Committed',[4,1,3,0,2],a(5).map(i=>i<c?1:-1)]);R('恢复从提交游标开始|Restart at the committed cursor',T('下一批 ','Next batch ')+'['+[4,1,3,0,2].slice(c,c+2)+']');break}
 case 'E51':{let k=ctl('日志版本|Trace',0,2,0),b=[['R','R','–'],['R','B','–'],['R','B','R']][k],v=['R','B','R'],j=v.findIndex((x,i)=>x!==b[i]);rows(['rank 0',v],['rank 1',b,v.map((_,i)=>i===j?2:1)]);R('找出首个分歧|First mismatched collective','R = reduce    ·    B = broadcast    ·    i = '+(j<0?'—':j));break}

 case 'E79':{let x=ctl('低四位原值|Low value',-7,7,-7),y=ctl('高四位原值|High value',-7,7,2),offset=ctl('编码偏移|Offset',7,8,7),v=x+offset+16*(y+offset);desc=T('第一项放在低四位，二进制从高位向低位显示。教学示例偏移 7，完整模块偏移 8，编解码须采用同一约定。','First input goes to the low nibble. Bits read high to low. The small example uses +7 and the full module uses +8. Match the decoder to the encoding.');rows(['原值|Input',[x,y]],['偏移编码|Codes',[x+offset,y+offset]],['位|Bits',v.toString(2).padStart(8,'0').split(''),[0,0,0,0,1,1,1,1]]);R('第一项放在低四位|First item in the low nibble',v+' = '+(x+offset)+' + 16 × '+(y+offset));break}
 case 'E82':{
  let parent=ctl('保留父序列|Retain parent',0,1,1),aGone=flag('删除第一条分支|Delete first branch'),n=1+parent+(aGone?0:1)
  let logical=2*parent+(aGone?3:6),stored=aGone?3:4
  rows(['父序列|Parent',parent?[1,2]:['—'],[1,1]],['分支 A|Branch A',aGone?['—']:[1,2,3],[1,1,2]],['分支 B|Branch B',[1,2,4],[1,1,2]],['前缀引用|Prefix refs',[n]])
  R('最后一个引用消失前保留公共前缀|Retain a prefix while referenced',logical+' → '+stored+'   ·   '+f(100*(1-stored/logical))+'%')
  desc=T('前两格只存一份。去掉父序列后，两个分支仍能读出前缀。再删除 A，只有位置 3 可以释放。','The first two slots are stored once. Removing the parent leaves both branches able to read the prefix. Removing A then frees only the entry holding 3.');break}
 case 'E83':{let v=ctl('中间值|Middle value',1,40,20),p=ctl('中间权重|Middle weight',0,.3,.05,.01);bars(['原始|Original','删除后|Pruned','绝对误差|Error'],[1+p*(v-1),1,p*(v-1)]);R('小权重也可能有很大贡献|A small weight can still matter','Δ = '+f(p*(v-1)));break}
 case 'E84':{let n=ctl('窗口|Window',1,8,3),s=ctl('步长|Stride',2,6,4),x=a(10),m=x.map(i=>Number(i<2)+Number(i>=10-n)+Number(i%s===0)); rows(['位置|Position',x],['规则命中数|Matches',m,m.map(q=>q?Math.min(q,2):-1)],['去重后|Unique',x.filter(i=>m[i])]);R('保留前两个位置并合并窗口与步长|Keep two global slots, a window and strided keys','N = '+m.filter(Boolean).length);break}
 case 'E67':{let x=ctl('多样性惩罚|Diversity penalty',.1,2,.5,.1);bars(['A₀','A₁','B₀','B₁'],[3,2.7,3-x,2.7]);R('第一组选中 0，第二组会改选吗？|Does the second group change its pick?','[3 − '+x+', 2.7, 1]   →   '+(3-x>=2.7?'0':'1'));break}
 case 'E70':{let u=ctl('均匀随机数|Uniform draw',0,.99,.7,.005);rows(['q',[.8,.2]],['p',[.5,.5]],['(p − q)⁺',[0,.3],[-1,1]]);R('草稿给出候选 0|Draft proposes token 0','u = '+f(u)+'   ·   p₀/q₀ = 0.625   →   '+(u<.625?T('接受 0','accept 0'):T('拒绝并补抽 1','reject, resample 1')));break}
 case 'E71':{let w=ctl('引导系数|Guidance',0,4,2,.1),t=ctl('温度|Temperature',.5,3,2,.1);rows(['u',[1,1]],['c',[2,0]],['u+w(c−u)',[f(1+w),f(1-w)]],['概率|Probability',S([(1+w)/t,(1-w)/t]).map(f),[1,1]]);R('改变条件引导强度|Change guidance strength','Δ = '+f(2*w/t));break}
 case 'E69':{let u=ctl('均匀随机数|Uniform draw',0,.99,.6,.01);rows(['候选|Tokens',['␣car','␣cat','cat']],['权重|Weights',[1,3,99]],['匹配 ␣ca|Match ␣ca',[.25,.75,0],[u<.25?1:0,u>=.25?1:0,-1]]);R('空格也属于前缀|Leading space belongs to the prefix','→ '+(u<.25?'␣car':'␣cat'));break}
 case 'E72':{let mu=ctl('阈值 μ|Cutoff μ',1,4,2.5,.05), b=[1,2,3,3],m=b.map(x=>x<=mu?2**(-x):0),z=sum(m);rows(['信息量|Bits',b],['原概率|Original',b.map(x=>2**(-x))],['截断后|Filtered',m.map(x=>f(x/z)),m.map(x=>x?1:-1)]);R('保留信息量不超过上限的词|Keep tokens within the cutoff','τ = 2 bit   ·   η = 0.5    →   k = '+m.filter(Boolean).length+'    ·    μ′ = '+f(mu+.5));desc=T('假设抽到第一个词，原始信息量为 1 比特。更新使阈值放宽 0.5。','Assume token 0 was drawn. Its original surprise is one bit, so the cutoff rises by 0.5.');break}
 case 'E108':{
  let end=ctl('末帧时间（毫秒）|Final frame (ms)',39,42,40),w=ctl('窗口半径|Radius',20,40,20),time=[0,end],audio=[0,20,40],A=[2,6,10],V=[4,8]
  const avg=v=>sum(v)/v.length
  let fwd=audio.map(t=>avg(V.filter((_,j)=>Math.abs(t-time[j])<=w))),rev=time.map(t=>avg(A.filter((_,j)=>Math.abs(t-audio[j])<=w)))
  let both=fwd.map((z,i)=>z+rev[2*audio[i]<=end?0:1])
  rows(['音频时间|Audio ms',audio],['正向|A → V',fwd.map(f)],['反向|V → A',rev.map(f)],['相加|Sum',both.map(f),[0,1,2]])
  R('把最后一帧推迟一毫秒|Delay the last frame by one millisecond','V = [0, '+end+'] ms    ·    y = ['+both.map(f).join(', ')+']')
  desc=T('音频值为 2、6、10，视频值为 4、8。两个方向都对可见项取均值。相加前找最近帧，等距时取前者。','Audio values are 2, 6, 10 and video values are 4, 8. Both directions average the visible entries. Before adding, use the nearest frame, taking the earlier one on ties.');break}
 case 'E96':{let d=ctl('整体平移|Translation',-8,8,0),rev=flag('交换输入顺序|Swap points'),b=[1+d,5+d];if(rev)b.reverse();rows(['x',b],['去中心|Centered',b.map(x=>x-3-d)],['归一化|Normalized',b.map(x=>(x-3-d)/2)],['最大池化|Max pool',[1,1],[1,1]]);R('用 [x, −x] 作为点特征|Use [x, −x] as point features','r = 2');break}
 case 'E109':{let k=flag('倒放|Reverse'),x=k?[4,2,1]:[1,2,4],v=[x[1]-x[0],x[2]-x[1]];rows(['帧|Frames',x],['差分|Change',v],['权重|Weights',['1/3','2/3']]);R('倒放会改变运动方向|Reversing the clip changes motion','y = '+f((v[0]+2*v[1])/3));break}
 case 'E102':{let k=ctl('总预算|Total budget',2,12,7),b=Math.min(k,10)-2,n=Math.min(1,Math.floor(b/4)+(b%4>2?1:0));rows(['容量|Capacity',[8,2,0]],['权重|Weights',[3,1,9]],['分配|Assigned',[1+b-n,1+n,0],[1,1,-1]]);R('每个非空模态先分一个位置|Reserve one slot per active modality',T('闲置 ','Unused ')+Math.max(0,k-10));break}
 case 'E88':{let k=ctl('k',1,2,1);rows(['A →',[.6,.8],[k===2?1:0,2]],['B →',[.8,.6],[2,k===2?1:0]]);R('两条正确图注都排在第二名|Both positives rank second','R@'+k+' = '+(k===1?0:1));break}
 case 'E103':{let p=ctl('图像权重|Image weight',0,1,.5,.05);rows(['图像|Image',[2,5]],['音频|Audio',[5,3]],['融合|Mixed',[f(5-3*p),f(3+2*p)],[1,1]]);R('混合两条低秩分支|Mix the adapter outputs','α = '+p+'    ·    1 − α = '+f(1-p));break}

 case 'F03':{
 let x=ctl('第一行的第一个输入|First feature in row 1',0,6,2),y=ctl('第一行的第二个输入|Second feature in row 1',0,6,3);
 rows(['X₀',[x,y]],['Y₀',[4*x+y+2,2*(x+y)],[1,2]],['Y₁',[6,2]]);
 R('改动一行输入，观察两列输出|One input row, two predictions','Y₀ = [4 × '+x+' + '+y+' + 2, 2 × ('+x+' + '+y+')]');break}
 case 'F07':{
 let x=ctl('输入 x₁|Input x₁',0,5,3),y=ctl('目标值|Target',0,7,3),z=[x-1,1-x],h=z.map(t=>Math.max(t,0)),p=2*h[0]-h[1]+1,delta=p-y,g=[2*delta*(z[0]>0),-delta*(z[1]>0)];
 rows(['z',z],['∂L/∂z',g,z.map(t=>t>0?1:-1)],['∂L/∂W₁',g.map(t=>t*x)],['∂L/∂W₂',g]);
 R('哪条路径还有梯度？|Which path carries the gradient?','ŷ = '+p+'   ·   ∂L/∂ŷ = '+delta+'   ·   x = ['+x+', 1]');
 desc=T('每列对应一个隐藏单元。下两行分别是它对第一、第二个输入权重的梯度。灰色表示 ReLU 关断。','Each column tracks one hidden unit. The last two rows show its incoming weight gradients for inputs 1 and 2. Gray means ReLU is inactive.');break}
 case 'F08':{
 let w=ctl('权重 w|Weight w',0,1.25,1,.01),h=ctl('差分步长 h|Step h',.01,.4,.01,.01),P=t=>2*Math.max(0,3*t-1)+1,F=t=>(P(t)-3)**2/2,g=(F(w+h)-F(w-h))/(2*h),r=w>1/3?6*(P(w)-3):0;
 bars(['L(w − h)','L(w + h)','ΔL / 2h','∂L / ∂w'],[F(w-h),F(w+h),g,r]);
 R('比较中心差分和手算梯度|Compare centered differences with the derivative',T('绝对差 ','Absolute gap ')+f(A(g-r))+(w-h<1/3&&w+h>1/3?T(' · 跨过了 ReLU 拐点',' · The interval crosses the ReLU kink'):''));break}
 case 'F09':{
 let epochs=ctl('训练轮数|Epochs',0,300,12),lr=ctl('学习率|Learning rate',0,.1,.05,.005);
 let samples=[[0,0,0],[0,1,1],[1,0,1],[1,1,0]],w=[[.7,-.7],[-.7,.7]],b=[-.1,-.1],v=[.5,.5],c=0;
 function net(x,y){let h=w.map(([u,r],i)=>Math.max(0,u*x+r*y+b[i]));return [h,sum(v.map((u,i)=>u*h[i]))+c]}
 for(let j=0;j<epochs;j++)for(let [x,y,t] of samples){let [h,p]=net(x,y),e=p-t;for(let i=0;i<2;i++){let g=e*v[i]*(h[i]>0);w[i][0]-=lr*g*x;w[i][1]-=lr*g*y;b[i]-=lr*g;v[i]-=lr*e*h[i]}c-=lr*e}
 let p=samples.map(([x,y])=>net(x,y)[1]),er=p.map((t,i)=>A(t-samples[i][2]));
 rows(['x',['00','01','10','11']],['目标|Target',[0,1,1,0]],['预测|Predicted',p.map(f),er.map(x=>x<.01?1:2)]);
 R('按代码顺序训练异或网络|Train XOR in the same sample order',T('最大绝对误差 ','Max absolute error ')+f(Math.max(...er))+'   ·   '+er.filter(x=>x<.01).length+' / 4   < 0.01');break}
 case 'E18':{
 let t=ctl('第二个头的查询|Head 2 query',-3,3,-1,.5),w=S([0,t*L(3)]);
 rows(['K',[0,'ln 3']],['H₁',[.25,.75]],['H₂',w.map(f)],['拼接|Concat',[5,f(10+8*w[1])],[1,2]]);
 R('各头分别计算，沿特征轴拼接|Compute separately, concatenate features','H₁ = 2 × 0.25 + 6 × 0.75   ·   H₂ = 10 × '+f(w[0])+' + 18 × '+f(w[1]));break}
 case 'E16':{
 let pos=ctl('填充列|Padded column',0,3,1),q=flag('同时屏蔽填充查询|Block padded queries');
 rows(...a(4).map(i=>{let m=a(4).map(j=>+(j>i||j===pos||(q&&i===pos)));return ['Q'+i,m,m.map(x=>x?-1:1)]}));
 R('因果约束与填充约束取并集|Combine causal and padding exclusions',T('1 表示屏蔽，0 表示可见。','1 blocks a key. 0 allows it. ')+T('完全屏蔽的行数 ','Fully blocked rows ')+(q||pos===0?1:0));break}
 case 'E15':{
 let x=ctl('整体平移|Shared offset',-1000,1000,1000,10),v=ctl('两项之差|Gap',0,9,1,.5),p=S([x,x+v]);
 rows(['输入|Scores',[x,x+v]],['减最大值|Shift',[-v,0]],['exp',[f(E(-v)),1]],['概率|Weights',p.map(f),[1,1]]);
 R('同时平移两项，概率会变吗？|Does a shared offset change softmax?',T('直接求指数（FP64）','Direct exponential (FP64) ')+(!Number.isFinite(E(x+v))?T('溢出','overflows'):E(x+v)===0?T('全为零','underflows to zero'):T('可归一化','can be normalized')));break}
 case 'E20':{
 let q=ctl('第一个头的查询|First query',-2,2,1,.25),v=ctl('共享的第二个值|Shared second value',0,10,6),x=S([0,q*L(3)])[1],y=.25;
 rows(['共享 V|Shared V',[2,v]],['H₁',[f(1-x),f(x)]],['H₂',[.75,.25]],['输出|Output',[f(2+(v-2)*x),f(2+(v-2)*y)],[1,1]]);
 R('同一组键值，不同的查询|Two queries share the same keys and values','K = [0, ln 3]   ·   Q = ['+q+', −1]');break}
 case 'E23':{
 let j=ctl('被挡住的列|Blocked column',0,2,1),inv=ctl('转换掩码语义|Invert exclusions',0,1,1),v=[2,8,20],m=a(3).map(i=>+(i===j)),ok=m.map(i=>inv?1-i:i),result=sum(v.filter((_,i)=>ok[i]))/sum(ok);
 rows(['V',v],['屏蔽表|Block',m],['允许表|Allow',ok,ok.map(x=>x?1:-1)]);
 R('把屏蔽表交给接受允许表的后端|Pass exclusions to a keep-mask backend',T('参考输出 ','Reference ')+(30-v[j])/2+'   ·   '+T('后端输出 ','Backend ')+result);break}
 case 'E27':{
 let i=ctl('译文位置|Target position',0,1,1),n=ctl('有效原文长度|Source length',0,3,2),src=[2,6,99],x=[1,3];
 rows(['译文|Target',x,x.map((_,j)=>j<=i?1:-1)],['原文|Source',src,src.map((_,j)=>j<n?1:-1)]);
 R('原文和译文各有一张可见表|Source and target use different masks',n?x[i]+' + '+(i+1)+' + '+f(sum(src.slice(0,n))/n)+' = '+f(x[i]+i+1+sum(src.slice(0,n))/n):T('原文为空，本例拒绝输入。','The example rejects an empty source.'));break}
 case 'E19':{
 let h=ctl('头数|Head count',1,8,4),w=ctl('每头宽度|Head width',1,12,8),n=w*h;
 bars(['d_model','H × d_head','Wₒ '+T('输出','out')],[24,n,24]);
 R('拼接后需要多宽的输出投影？|How wide is the output projection?','[B, T, '+n+'] × ['+n+', 24] → [B, T, 24]    ·    '+(n*24)+T(' 个权重',' weights'));break}
 case 'E25':{
 let x=[1,ctl('第二个分量|Second feature',-3,6,3,.5)],norm=x=>{let m=sum(x)/2;return x.map(t=>(t-m)/Math.sqrt((x[0]-m)**2+1e-8))},twice=v=>v.map(t=>2*t),plus=v=>v.map((t,i)=>t+x[i]);
 rows(['x',x],['Pre',plus(twice(norm(x))).map(f)],['Post',norm(plus(twice(x))).map(f)],['Sandwich',plus(norm(twice(norm(x)))).map(f)]);
 R('在三种位置插入归一化|Move normalization around the residual','F(x) = 2x     ·     ε = 10⁻⁸');break}
 case 'E61':{
 let n=ctl('收到的词数|Tokens received',0,6,4),end=flag('输入结束|Flush at end'),v=[4,8,5,8,9,7],stop=n>=5,pending=n>0&&!stop&&v[n-1]===8&&!end,sent=stop?3:n-Number(pending);
 rows(['到达|Arrived',v.map((x,i)=>i<n?x:'·')],['缓存|Buffer',v.map((x,i)=>pending&&i===n-1?x:'·')],['已发出|Sent',v.map((x,i)=>i<sent?x:'·'),a(6).map(i=>i<sent?1:-1)]);
 R('等待停止序列的后半段|Hold back a possible stop prefix','stop = [8, 9]   ·   '+(stop?T('已停止，忽略后续词','Stopped, ignore the rest'):pending?T('暂存 8','Holding 8'):T('没有待定词','No pending token')));break}
 case 'E60':{
 let batch=ctl('每批条数|Batch size',1,4,2),v=[1,5,2,4],s=[0,2,3,1],ordered=s.map(i=>v[i]);
 function waste(x){let t=0;for(let i=0;i<x.length;i+=batch){let z=x.slice(i,i+batch);t+=Math.max(...z)*z.length-sum(z)}return t}
 let fmt=x=>x.map((v,i)=>Math.floor(i/batch)%2?2:1);
 rows(['原顺序|Original',v,fmt(v)],['排序后|Sorted',ordered,fmt(ordered)],['请求号|Request',s],['还原顺序|Inverse',a(4).map(i=>s.indexOf(i))]);
 R('先按长度组批，再还原顺序|Batch by length and restore request order',T('填充数 ','Padding ')+waste(v)+' → '+waste(ordered));break}
 case 'E17':{
 let x=ctl('未来的值|Future value',-100,100,100,5),bad=flag('遗漏因果掩码|Omit causal mask'),avg=(8+x)/3;
 rows(['值|Values',[2,6,x]],['正确|Causal',[2,4,f(avg)]],['实测|Observed',bad?[f(avg),f(avg),f(avg)]:[2,4,f(avg)],bad?[2,2,1]:[1,1,1]]);
 R('改变未来，检查前两行|Change the future and watch the first two rows',T('第 2 行与参考值之差 ','Difference in row 2 ')+f(bad?avg-4:0));break}
 case 'E41':{
 let theta=ctl('查询旋转角度|Query angle',0,180,90,5),phi=ctl('键旋转角度|Key angle',0,180,90,5),a0=(theta-phi)*Math.PI/180,one=f(2*Math.cos(a0)),two=f(3*Math.sin(a0));
 rows(['查询头|Q head',a(4)],['共享键|K head',[0,0,1,1],[1,1,2,2]],['点积|Dot',[one,one,two,two]]);
 R('旋转后，每两个头仍共用一个键|A rotated key is still shared by two heads','θQ − θK = '+(theta-phi)+'°');break}


 case 'E29':{
  let p=ctl('已缓存词数|Cached tokens',0,8,3),n=ctl('新块长度|Chunk length',1,5,2),ids=a(n,p),r=ids.map(i=>i%4);
  rows(['块内下标|Local index',a(n)],['绝对位置|Position',ids,ids.map(()=>1)],['cos',r.map(i=>[1,0,-1,0][i])],['sin',r.map(i=>[0,1,0,-1][i])]);
  R('从缓存末尾接着旋转|Rotate the next chunk','position_ids = ['+ids.join(', ')+']    ·    θ = position × π/2');
  desc=T('每个新词都从 [1, 0] 出发。下两行给出旋转后的两维。只移动缓存长度，观察块内同一列的方向。','Each new token starts at [1, 0]. The bottom rows show its rotated coordinates. Change only the cache length and follow a single column.');break}
 case 'E31':{
  let n=ctl('本次有效长度|Effective length',1,16,8),j=flag('坐标对编号|Pair index'),w=j ? .01 : 1,m=n>4,
  z=[w,w/(m?4:1),w/(m?n/4:1),w/(m&&j?4:1)];
  let names=[T('原频率','Original'),T('线性','Linear'),T('动态','Dynamic'),'NTK'];
  z.forEach((v,i)=>{
   let y=35+i*51;
   svg+=txt(111,y+5,names[i],ink,15,550,'end')+rect(128,y-11,340*v/w,22,[blue,teal,coral,'#c4b0ff'][i],3)+txt(582,y+5,Number(v.toFixed(6)),ink,15,600,'end')
  });
  R('越过训练窗口后，频率如何变？|Frequencies beyond the training window','L = '+n+'    ·    ω = '+w+'    ·    '+T('动态倍率 ','Dynamic factor ')+f(Math.max(1,n/4)));
  desc=T('原窗口长 4，最大倍率 4，头宽为 4。小例按当前长度计算动态倍率。切换到第 1 对坐标，再看 NTK 的变化。','Window 4, maximum factor 4, head width 4. This experiment uses the current length for dynamic scaling. Switch to pair 1 to inspect NTK.');break}
 case 'E33':{
  let n=ctl('序列长度|Sequence length',2,3,3),bad=flag('误把头轴当位置轴|Use head as position'),v=a(n),ang=['0°','90°','180°'],one=['(1, 0)','(0, 1)','(−1, 0)'],two=['(2, 0)','(0, 2)','(−2, 0)'],err=bad&&n!==2;
  rows(['位置|Position',v],['应有角度|Expected',v.map(i=>ang[i])],...([one,two].map((t,h)=>[T('头 ','Head ')+h,v.map(i=>err?'×':t[bad?h:i]),v.map(i=>bad&&(err||i!==h)?2:1)])));
  R('位置表如何广播到两个头？|Broadcast angles to two heads',err?T('位置轴长 3，无法匹配头轴长 2','Length 3 cannot broadcast to 2 heads'):bad?T('形状匹配，但同一列用了两个角度','Shapes match, but each column uses two angles'):'[B, L, 1, d/2] → [B, L, H, d/2]');
  desc=T('同一列的两个头应共用角度。把长度改成 2，再启用错误布局，观察哪两个结果变了。','Both heads in a column should share an angle. Set the length to 2 and enable the wrong layout to find the two incorrect results.');break}
 case 'E37':{
  let r=ctl('旋转占比|Rotary fraction',.25,1,.5,.25),p=ctl('位置|Position',0,6,1),m=2*Math.floor(2*r),x=[1,0,3,4],y=x.slice();
  for(let j=0;j<m;j+=2){let t=p*10000**(-j/m),c=Math.cos(t),s=Math.sin(t);y[j]=x[j]*c-x[j+1]*s;y[j+1]=x[j]*s+x[j+1]*c}
  rows(['原向量|Input',x],['通道|Channels',a(4).map(i=>i<m?'旋转|Rotate':'保留|Keep'),a(4).map(i=>i<m?1:-1)],['结果|Output',y.map(f),a(4).map(i=>i<m?1:0)]);
  R('哪些通道会改变？|Which channels rotate?','m = '+m+'    ·    Σ yᵢ² = '+f(sum(y.map(v=>v*v))));
  desc=T('按小例的约定，旋转宽度向下取偶数，相邻坐标配对。把比例从 0.5 调到 0.75，观察宽度是否改变。','This example rounds the width down to an even number and pairs adjacent coordinates. Compare fractions 0.5 and 0.75.');break}
 case 'E38':{
  let k=ctl('位置 n = 2ᵏ，调节 k|Exponent k in n = 2ᵏ',8,17,17),n=2**k,b=n/8,p=b-.125,h=k>=12?b:p;
  rows(['位置|Position',[n-1,n]],['高精度角度|Exact angle',[p,b],[1,1]],['FP16',[h,b],[h===b?2:1,h===b?2:1]],['两者角差|Angle gap',[b-p,b-h],[1,h===b?2:1]]);
  R('半精度会把两个角度合并吗？|Can FP16 merge neighboring angles?','cos(Δθ) = '+Math.cos(.125).toFixed(6)+'    ·    FP16 → '+Math.cos(b-h).toFixed(6));
  desc=T('每步 0.125 弧度。末行左边是精确角差，右边是先将两个角度舍入到 FP16 再相减。这里保留整数位置。','Each step adds 0.125 radians. The last row compares the exact gap on the left with the gap after rounding each angle to FP16 on the right. Positions stay integral.');break}
 case 'E39':{
  let last=ctl('最后请求的位置|Last requested position',0,12,9),n=2,pos=[3,2,last],added=[],cap=[];
  for(let p of pos){let size=p<n?n:Math.max(2*n,p+1);added.push(size-n);cap.push(size);n=size}
  rows(['请求位置|Request',pos],['新增行数|Rows added',added,added.map(x=>x?2:1)],['表长|Table size',cap]);
  R('位置命中和按需扩容|Cache hits and table growth','2 → '+cap.join(' → '));
  desc=T('起初有第 0、1 行。缺行时取旧长度的两倍与请求位置加一中的较大值。最后分别请求位置 3、4、9。','Rows 0 and 1 are ready. On a miss, use the larger of twice the old length and the requested index plus one. Try final indices 3, 4 and 9.');break}
 case 'E40':{
  let d=ctl('前向角度（度）|Forward angle (°)',0,360,90,15),t=d*Math.PI/180,c=Math.cos(t),s=Math.sin(t),h=1e-5,
  loss=(x,y)=>3*(c*x-s*y)+4*(s*x+c*y),g=[3*c+4*s,-3*s+4*c],
  fd=[(loss(1+h,2)-loss(1-h,2))/(2*h),(loss(1,2+h)-loss(1,2-h))/(2*h)],e=Math.max(...g.map((v,i)=>A(v-fd[i])));
  rows(['上游梯度|Upstream',[3,4]],['解析梯度|Analytic',g.map(f),[1,1]],['中心差分|Finite diff.',fd.map(f),[1,1]]);
  R('反向传播把梯度转回去|Rotate the gradient back','‖g‖ = '+f(Math.hypot(...g))+'    ·    max Δ = '+e.toExponential(2));
  desc=T('在 (1, 2) 处，每次只改变一个输入坐标，前后各移动 0.00001。比较两种方法算出的梯度，最大绝对差应小于 0.000001。','At (1, 2), change one coordinate at a time by ±0.00001. The largest absolute difference between the two gradient estimates should stay below 0.000001.');break}
 case 'E42':{
  let p=ctl('第一项与末项的编号|First and last ID',0,3,3),q=ctl('中间项的编号|Middle ID',0,3,0),ids=[p,q,p],src=a(4);
  rows(['缓存表|Cache',src,src.map(i=>ids.includes(i)?1:-1)],['读取顺序|Read order',ids,[1,2,1]],['cos',ids.map(i=>f(Math.cos(i)))],['sin',ids.map(i=>f(Math.sin(i)))]);
  R('重复编号也要按原序返回|Preserve repeated indices and order',T('不同表行 ','Distinct rows ')+new Set(ids).size+'    ·    '+T('输出行数 3','Output rows 3'));
  desc=T('缓存表共有 4 行，每行存一对余弦和正弦。让中间项也读取相同编号，检查输出是否仍有三列。','The cache holds four cosine and sine pairs. Set the middle ID to match the others and verify that all three output columns remain.');break}
 case 'E36':{
  let p=ctl('双向前缀长度|Bidirectional prefix length',0,4,2),counts=[];
  for(let j=0;j<4;j++)svg+=txt(135+76*j,22,'K'+j,j<p?teal:ink);
  svg+=txt(493,22,T('可见数','Visible'));
  for(let i=0;i<4;i++){
   let y=30+48*i,count=0;
   svg+=txt(69,y+26,'Q'+i,i<p?teal:ink);
   for(let j=0;j<4;j++){
    let prefix=i<p&&j<p,ok=prefix||j<=i;
    count+=Number(ok);
    svg+=rect(100+76*j,y,70,41,prefix?mint:ok?'#3e5486':cloud,4)+txt(135+76*j,y+26,ok?'1':'·',ok?ink:'#aba8cb',17)
   }
   counts.push(count);svg+=txt(493,y+26,count,ink,17)
  }
  R('前缀边界只改变可见性|Only visibility changes at the prefix boundary','positions = [0, 1, 2, 3]    ·    '+T('每行 ','Counts ')+ '['+counts.join(', ')+']');
  desc=T('行是查询，列是键。绿色方块允许双向访问，蓝色方块按因果顺序开放。把前缀长度调到 0 或 4，位置编号都不变。','Rows are queries and columns are keys. Green cells form a bidirectional prefix. Blue cells follow causal order. Positions stay fixed even at prefix lengths 0 and 4.');break}
 case 'E43':{
  let p=ctl('位置编号|Position',0,12,6),s=ctl('扩展倍率|Length factor',1,4,2),slow=p/100,
  z=[p,slow],u=[p/s,slow/s],v=[p,slow/s],fmt=x=>Number(x.toFixed(6));
  rows(['坐标对|Pair',['0','1']],['外推|Extrapolate',z.map(fmt),[1,0]],['线性插值|Linear',u.map(fmt),[0,2]],['静态 NTK|Static NTK',v.map(fmt),[1,2]]);
  R('缩放对两组角度的影响|Scaling changes the two angles differently','d = 4    ·    θ₀ = 10000    ·    θNTK = '+(10000*s*s));
  desc=T('每格是旋转的弧度数。观察最后一行，第一对坐标和直接外推一致，第二对和线性插值一致。这里头宽固定为 4。','Angles are in radians. With head width 4, the first NTK pair agrees with extrapolation and the second agrees with linear interpolation.');break}
 case 'E44':{
  let x=ctl('第一维 x|First coordinate x',-4,4,3),y=ctl('第二维 y|Second coordinate y',-4,4,4),ms=ctl('总耗时（毫秒）|Total time (ms)',2,16,8),z=[-y,x];
  rows(['输入|Input',[x,y]],['矩阵乘法|Matrix',[0*x-y,x+0*y],[1,1]],['复数乘法|Complex',z,[1,1]],['直接旋转|Direct',z,[1,1]]);
  R('先核对输出，再计算吞吐量|Check the output before measuring throughput','2 × 4096 / ('+ms+' ms) = '+f(8192000/ms)+' tokens/s');
  desc=T('统一旋转 90°，三种写法都应得到 (−y, x)。两次各处理 4096 个词元。耗时由滑块指定，只用来验证计量公式。','A 90° rotation should give (−y, x) in all three forms. Two runs process 4,096 tokens each. The time is illustrative and only tests the rate calculation.');break}
 case 'E30':{
  let k=ctl('第一段长度|First chunk length',1,3,2),reset=flag('第二段从零开始|Restart chunk two at zero'),idx=a(4),pos=idx.map(i=>reset&&i>=k?i-k:i),v=['(1, 0)','(0, 1)','(−1, 0)','(0, −1)'],h=idx.map(i=>i<k?0:reset?2:1);
  rows(['分段|Chunk',idx.map(i=>i<k?'A':'B'),h],['使用位置|Position',pos,h],['整段旋转|Full pass',v],['分段旋转|Chunked',pos.map(i=>v[i]),h]);
  R('接缝处的方向能否对齐？|Do the rotations agree across the split?','offset = '+(reset?0:k)+'    ·    '+(reset?T('首次不一致的位置 ','First mismatch at ')+k:T('四个位置完全一致','All four positions agree')));
  desc=T('四个输入都是 (1, 0)，每步转 90°。切换第二段的起点，比较后两行。实际有补位时，偏移量只计入有效词元。','Each input is (1, 0). One step rotates by 90°. Change the second offset and compare the last two rows. With padding, only valid tokens advance the offset.');break}

 case 'E45':{
  let cap=ctl('裁剪上限|Norm limit',.5,7,2.5,.5),lr=ctl('学习率|Learning rate',0,.3,.1,.025),k=Math.min(1,cap/5);
  svg+=ln(14,114,236,114)+ln(125,10,125,218)+circle(125,114,cap*14,'none',line,1.5);
  svg+=arrow(125,114,167,58,blue,6)+arrow(125,114,125+42*k,114-56*k,coral,3);
  svg+=txt(402,51,T('平均梯度','Mean gradient')+'   [3, 4]',blue,17)+txt(402,102,T('裁剪后','Clipped')+'   ['+f(3*k)+', '+f(4*k)+']',coral,17)+txt(402,159,T('新权重','Weights')+'   ['+f(1-3*k*lr)+', '+f(1-4*k*lr)+']',ink,17);
  desc=T('两批梯度分别是 [6,0] 和 [0,8]。先求平均，再按同一比例缩短两个分量。初始权重是 [1,1]。','Average [6,0] and [0,8] before scaling both coordinates together. Initial weights are [1,1].');
  R('先累积，再按范数裁剪|Clip the averaged gradient','‖g‖ = 5   ·   k = min(1, '+cap+' / 5) = '+f(k));break}
 case 'E10':{
  let n=ctl('第二条有效长度|Second length',1,3,1),left=flag('左侧填充|Left padding'),w=Math.max(n,2),ids=[],ms=[],ys=[],colors=[];
  for(let [x,y] of [[[4,0],[-100,0]],[[7,0,8].slice(0,n),[7,0,8].slice(0,n)]])for(let j of a(w)){
   let t=j-(left?w-x.length:0),ok=t>=0&&t<x.length;
   ids.push(ok?x[t]:0);ms.push(+ok);ys.push(ok?y[t]:-100);colors.push(ok?x[t]===0?1:0:-1)
  }
  rows(['样本|Sample',a(2*w).map(j=>j<w?'A':'B')],['词元|IDs',ids,colors],['有效|Valid',ms,colors],['标签|Labels',ys,ys.map(t=>t===-100?-1:1)]);
  desc=T('绿色的 0 是真实词元。灰色的 0 是填充。A 的首词可以被读取，但它的标签被手动屏蔽。','Green zeros are real tokens. Gray zeros are padding. The first token of A remains visible with its target excluded.');
  R('词元为零，标签需要屏蔽吗？|Does token zero need a mask?',T('有效位置 ','Valid positions ')+sum(ms)+' / '+2*w);break}
 case 'E11':{
  let w=ctl('每块容量|Block width',2,8,5),blocks=[],b=[];
  for(let x of [[1,2],[3,4],[5]]){
   if(b.length&&b.length+1+x.length>w){blocks.push(b);b=[]}
   if(b.length)b.push(9);b.push(...x)
  }
  blocks.push(b);let slots=blocks.length*w,used=sum(blocks.map(b=>b.length));
  rows(...blocks.map((b,i)=>[T('块 ','Block ')+(i+1),a(w).map(j=>b[j]??0),a(w).map(j=>j>=b.length?-1:b[j]===9?2:1)]));
  desc=T('只在同一块的两条样本之间写入 9。橙色的分隔符占用容量，灰色的填充留在块尾。','Insert 9 only between samples sharing a block. Orange separators use capacity. Gray zeros pad the tail.');
  R('每块能放多少实际内容？|How much of each block is content?',T('内容利用率 ','Content ')+f(500/slots)+'%   ·   '+T('含分隔符 ','With separators ')+f(100*used/slots)+'%');break}
 case 'E62':{
  let w=ctl('窗口长度|Window',1,6,3),n=ctl('已读词元|Tokens read',1,6,4),x=a(n,1),z=x.slice(-w),old=x.map((_,i)=>sum(x.slice(0,i+1))).slice(-w),fresh=z.map((_,i)=>sum(z.slice(0,i+1)));
  rows(['完整输入|All tokens',x,x.map(i=>i<=n-w?-1:1)],['保留|Retained',z],['直接截取|Sliced sums',old,old.map((v,j)=>v===fresh[j]?1:2)],['重建|Rebuilt',fresh,fresh.map(()=>1)]);
  desc=T('用前缀和模拟依赖上下文的缓存。直接截取会把已移除词元的贡献带到新窗口。','Prefix sums stand in for context-dependent states. A sliced sum still includes the removed prefix.');
  R('截短上下文时为什么要重建？|Why rebuild after truncation?',T('重建次数 ','Rebuilds ')+Math.max(0,n-w)+'   ·   Δ = '+(old[0]-fresh[0]));break}
 case 'E77':{
  let n=ctl('已写入位置数|Positions written',0,6,3),i=ctl('查询逻辑下标|Logical index',0,5,2),page=2-Math.floor(i/2),slot=i%2;
  for(let j of a(3)){
   let y=48+j*60;svg+=txt(108,y+6,T('物理页 ','Page ')+j);
   for(let z of a(2)){let k=(2-j)*2+z,x=178+z*188;
    svg+=rect(x,y-23,172,46,k>=n?cloud:k===i?peach:mint,3)+txt(x+86,y+5,k<n?'t'+k+'  ('+(k+1)+', '+(k+4)+')':'·')
   }
  }
  desc=T('每页有两个槽，从空闲栈末尾依次取页 2、1、0。括号里是该位置的键和值。','Each page has two slots. Pop pages 2, 1 and 0 from the free stack. Parentheses hold the key and value.');
  R('从逻辑位置找到物理页和槽位|Translate a logical position',T('空闲页 ','Free pages ')+(3-Math.ceil(n/2))+'   ·   t'+i+' → '+(i<n?T('页 ','page ')+page+T('，槽 ',' / slot ')+slot:T('尚未写入','not written')));break}
 case 'E13':{
  let p=ctl('末词概率|Final probability',0,1,.125,.025),n=ctl('有效目标数|Valid targets',0,2,2),ps=[.5,0,p],v=[n>0,false,n>1],bits=ps.map((x,i)=>v[i]?x?f(-L(x)):'∞':'·'),out=n===0?'None':n===1?'2':p?f(E((-L(.5)-L(p))/2)):'∞';
  rows(['标签|Label',[n>0?8:-100,-100,n>1?6:-100]],['概率|Probability',ps.map(f),v.map(k=>k?1:-1)],['−ln p',bits,v.map(k=>k?1:-1)]);
  desc=T('先去掉忽略项，再平均负对数概率，最后取指数。零概率只有在标签有效时才使结果变为无穷。','Exclude masked labels before averaging negative log probabilities and exponentiating. A zero probability matters only for a valid target.');
  R('忽略项如何影响困惑度？|Which tokens count toward perplexity?','N = '+n+'   ·   PPL = '+out);break}
 case 'E47':{
  let g=ctl('放大后的梯度|Scaled gradient',-16,16,12),bad=flag('下一步溢出|Overflow on step two'),clip=Math.max(-1,Math.min(1,g/8)),w=1-.1*clip,last=bad?w:w-.1*clip;
  rows(['更新|Step',[1,2]],['原始读数|Scaled',[g,bad?'∞':g],[0,bad?2:0]],['还原并裁剪|Clipped',[f(clip),bad?'·':f(clip)]],['权重|Weight',[f(w),f(last)],[1,bad?2:1]]);
  desc=T('先除以 8，再把梯度限制到 [−1,1]。若第二次出现无穷值，保留第一次的权重并减半倍率。','Divide by 8 before clipping to [−1,1]. An infinite second gradient preserves the first update and halves the scale.');
  R('反缩放和裁剪的顺序|Unscale before clipping','η = 0.1   ·   '+T('下次倍率 ','Next scale ')+(bad?4:8));break}
 case 'E54':{
  let stop=ctl('中断前批数|Batches before pause',0,3,2),lost=flag('只恢复权重|Restore weights only'),g=[2,4,6,8],used=lost?g.slice(stop):g,avg=sum(used)/4,ok=used.length===4;
  rows(['小批梯度|Gradients',g,g.map((v,i)=>i<stop?lost?-1:2:1)],['断点累加和|Saved sum',[sum(g.slice(0,stop))]],['已收批数|Collected',[used.length],[ok?1:2]],['权重|Weight',[ok?f(1-.1*avg):1],[ok?1:2]]);
  desc=T('每四批才更新一次。橙色是断点前保留的梯度，灰色是丢失的梯度。计数不足四批时，不执行更新。','One update needs four batches. Orange gradients survive the pause and gray ones are lost. A partial group cannot trigger an update.');
  R('中断后能否凑齐四批梯度？|Can the restored accumulator finish its group?',ok?'w = 1 − 0.1 × 5 = 0.5':T('仍待累积 ','Remaining batches ')+(4-used.length));break}
 case 'E56':{
  let opt=ctl('优化器步号|Optimizer step',6,9,7),v=ctl('格式版本|Format version',1,2,1),k=ctl('游标步号|Cursor step',6,9,8),b=[8,opt,k,8],ok=b.every(n=>n===8)&&v===1;
  rows(['组件|Component',T(['权重','动量','游标','随机状态'],['Weights','Momentum','Cursor','RNG'])],['快照步号|Step',b,b.map(n=>n===8?1:2)],['格式|Format',['v'+v],[v===1?1:2]]);
  desc=T('此处只演示快照准入检查。支持的格式版本是 1，四份状态应全部来自第 8 步。','This experiment isolates snapshot validation. Only version 1 is supported and all four states must come from step 8.');
  R('哪些状态属于同一次更新？|Which states share one update?',ok?T('可以恢复第 8 步','Restore step 8'):v!==1?T('拒绝恢复，版本不兼容','Rejected due to incompatible version'):T('拒绝恢复，步号不同','Rejected due to mismatched steps'));break}

 case 'E99':{
  let q=ctl('第一条查询|First query',-2,2,1,.25),z=ctl('第二个图块值|Second patch',0,4,2,.5),result=[];
  for(let [i,v] of [q,-q].entries()){
   let y=55+i*103,p=S([0,v*z])[1],end=125+309*(1-p);result.push(z*p);
   svg+=txt(106,y+4,'q = '+f(v),ink,16,600,'end')+rect(125,y-18,309*(1-p),36,mint,0)+rect(end,y-18,309*p,36,peach,0);
   svg+=txt(125,y+41,'p₀ = '+f(1-p),teal,15,600,'start')+txt(434,y+41,'p₁ = '+f(p),coral,15,600,'end')+txt(516,y+5,'→ '+f(z*p),ink,19)
  }
  desc=T('第一块取值为 0，第二块取值可调。两条查询互为相反数。橙色长度表示给第二块的权重。','The first patch is zero. Move the second patch value and compare opposite queries. Orange shows the weight on the second patch.');
  R('同一张图，两条查询各读到什么？|Two queries over the same patches','y₁ + y₂ = '+f(result[0]+result[1]));break}
 case 'E100':{
  let rounds=ctl('读取轮数|Read rounds',1,4,2),count=ctl('有效图块数|Valid patches',0,3,2),x=[[],[2],[0,2],[0,1,2]][count],h=[0,-1],states=[[0],[-1]];
  for(let i of a(rounds))for(let j of a(2)){
   if(count){
    let p=S(x.map(t=>h[j]*t));h[j]+=sum(x.map((v,k)=>v*p[k]))
   }
   states[j].push(f(h[j]))
  }
  rows(['轮次|Round',a(rounds+1)],['h₁',states[0],a(rounds+1).map(i=>i>0&&count?1:0)],['h₂',states[1],a(rounds+1).map(i=>i>0&&count?2:0)]);
  desc=T('第 0 轮是可学习的初值。每轮用上轮结果查询同一组图块，再把读到的向量加回去。空输入保留初值。','Round 0 holds the learned starting values. Each round queries the same patches with the previous state and adds the readout. Empty inputs retain the initial values.');
  R('潜向量如何逐轮更新？|How do latent states evolve?','x = ['+x.join(', ')+']   ·   present = '+(count?'True':'False'));break}
 case 'E106':{
  let m=ctl('目标位置数|Output slots',1,5,2),tail=ctl('末帧值|Last value',0,20,10),x=[2,4,6,8,tail],edges=a(m+1).map(i=>Math.floor(i*5/m));
  svg+=txt(104,54,T('音频帧','Frames'),ink,15,600,'end')+txt(104,167,T('均值','Means'),ink,15,600,'end');
  for(let i of a(m)){
   let l=edges[i],r=edges[i+1],y=sum(x.slice(l,r))/(r-l),c=i%2?peach:mint,center=120+46*(l+r);
   for(let j=l;j<r;j++){
    let u=120+92*j;svg+=rect(u+2,25,88,48,c,3)+txt(u+46,55,x[j],ink,18)+ln(u+46,75,center,133,line,2)
   }
   svg+=rect(120+92*l+3,137,(r-l)*92-6,48,c,3)+txt(center,167,f(y),ink,18)+txt(center,209,'n = '+(r-l),ink,14)
  }
  desc=T('目标区间的左右端点向下取整。最后一个右端点总是 5，拖动末帧值可以核对它的贡献。','Floor both interval boundaries. The final boundary is always 5. Adjust the last frame to check its contribution.');
  R('五帧不能整除时怎么分组？|Pool five frames without dropping the tail',T('分组边界 ','Boundaries ')+'['+edges.join(', ')+']');break}
 case 'E09':{
  let b=ctl('第二篇起点|Second document starts at',1,4,2),q=ctl('查看查询下标|Inspect query',0,4,2),tokens=[4,5,8,9,2],seen=[];
  svg+=txt(62,26,T('查询','Query'))+txt(178,26,T('标签','Label'))+txt(350,26,T('可见键的下标','Visible key indices'));
  for(let i of a(5)){
   let y=49+36*i,start=i<b?0:b;
   svg+=rect(17,y-15,91,31,i===q?peach:cloud,2)+txt(62,y+5,'q = '+i)+txt(178,y+5,i===start?-100:tokens[i],i===start?coral:ink);
   for(let j of a(5)){
    let ok=j>=start&&j<=i,x=228+j*60;if(ok&&i===q)seen.push(j);
    svg+=rect(x,y-15,55,31,ok?i===q?peach:mint:cloud,3)+txt(x+27,y+5,ok?j:'·',ok?ink:line)
   }
  }
  svg+=ln(15,31+36*b,529,31+36*b,coral,1.5)+ln(225+60*b,31,225+60*b,214,coral,1.5);
  desc=T('固定词元为 [4,5,8,9,2]。每篇的首标签设为 −100。左右两篇还须分别做因果遮挡，避免后文读到前篇。','Tokens are [4,5,8,9,2]. Ignore the first target of each document and apply separate causal masks to prevent cross-document reads.');
  R('拼接文档后谁能看见谁？|Visibility across a document boundary','q'+q+' → ['+seen.join(', ')+']');break}
 case 'E48':{
  let g=ctl('原始梯度|Unscaled gradient',480,544,512),power=ctl('倍率指数|Scale exponent',5,8,7),scale=2**power,values=[g*scale,g*scale/2],ok=values[0]<=65504;
  svg+=txt(277,28,T('缩放梯度与 FP16 上限','Scaled gradients and the FP16 limit'),ink,16);
  let w=398/140000,cut=137+65504*w;
  for(let j of a(2)){
   let val=values[j],y=75+71*j;
   svg+=txt(121,y+6,'× '+scale/(j+1),ink,16,600,'end')+rect(137,y-15,w*val,30,val>65504?coral:teal,2)+txt(585,y+6,val,ink,14,600,'end')
  }
  svg+=ln(cut,44,cut,177,ink,2,'4 4')+txt(cut,203,'65 504',ink,15);
  desc=T('上条用当前倍率，下条试算减半后的结果。教学示例按 FP16 最大有限值判断溢出。初值为 1，学习率为 1/1024。','Compare the chosen scale with half that scale. The small example checks the maximum finite FP16 value. Start from 1 with learning rate 1/1024.');
  R('这一轮能否安全更新？|Can this step update the weight?',(ok?T('更新','Update'):T('跳过','Skip'))+'   ·   w = '+f(ok?1-g/1024:1)+'   ·   '+T('下次倍率 ','Next scale ')+(ok?scale:scale/2));break}
 case 'E80':{
  let budget=ctl('总字节预算|Byte budget',64,640,256,32),n=ctl('已写入位置数|Steps written',1,7,5),limit=Math.floor(budget/128),start=Math.max(0,n-limit),states=a(n).map(i=>i<start?-1:1);
  rows(...a(4).map(j=>[T('层 ','Layer ')+j,a(n).map(i=>i<start?'·':i),states]));
  desc=T('每层每步写入两份缓存，各有两个头、每头四个半精度值，共 32 字节。灰格是已淘汰的位置。','Each layer stores two KV arrays with two heads of four half-precision values, or 32 bytes per step. Gray slots have been evicted.');
  R('四层共用一笔缓存预算|Split one KV budget across four layers',limit?T('每层容量 ','Slots per layer ')+limit+'   ·   '+128*Math.min(n,limit)+' / '+budget+' B':T('拒绝写入，四层至少需要 128 B','Reject the write. Four layers require at least 128 B.'));break}
 case 'E81':{
  let t=ctl('位置 2 的最近访问时刻|Last access at index 2',1,10,3),c=ctl('位置 3 的累计访问数|Hits at index 3',1,9,1),times=[0,8,t,9,10],counts=[0,5,4,c,0],idx=[1,2,3];
  let oldest=idx.slice().sort((i,j)=>times[i]-times[j]||i-j)[0],least=idx.slice().sort((i,j)=>counts[i]-counts[j]||times[i]-times[j]||i-j)[0],keys=[1,oldest,least];
  rows(['位置|Index',a(5),[-1,0,0,0,-1]],['上次访问|Last access',times,a(5).map(i=>i===oldest?2:i===0||i===4?-1:0)],['次数|Hits',counts,a(5).map(i=>i===least?1:i===0||i===4?-1:0)],['淘汰|Evict',keys.map((v,j)=>['FIFO','LRU','LFU'][j]+' → '+v),[0,2,1]]);
  desc=T('位置 0、4 受保护。访问次数并列时先淘汰更久未用的位置。时间也相同则选下标较小的一个。','Indices 0 and 4 are protected. Break frequency ties by older access time, then by the smaller index.');
  R('同一份日志，三种淘汰选择|Three eviction policies on one trace','FIFO = 1   ·   LRU = '+oldest+'   ·   LFU = '+least);break}
 case 'E94':{
  let p=ctl('细尺度权重|Fine weight',0,1,.6,.05),j=ctl('查看区域下标|Region to inspect',0,3,0),x=a(16,1),v=[];
  for(let i of a(16)){
   let r=Math.floor(i/4),k=i%4,zone=2*Math.floor(r/2)+Math.floor(k/2),u=15+43*k,y=41+43*r;
   svg+=rect(u,y,40,40,zone===j?peach:cloud,2)+txt(u+20,y+25,x[i])
  }
  for(let i of a(4)){
   let r=Math.floor(i/2),k=i%2,base=8*r+2*k,m=sum([0,1,4,5].map(d=>x[base+d]))/4;
   v.push(m);
   for(let s of a(2)){
    let u=228+184*s+79*k,y=49+78*r;
    svg+=rect(u,y,75,74,i===j?peach:mint,3)+txt(u+37,y+43,f(s?p*m+(1-p)*(i+1):m),ink,17)
   }
  }
  svg+=txt(99,24,T('细尺度','Fine grid'))+txt(307,24,T('池化结果','Pooled'))+txt(488,24,T('融合结果','Fused'));
  desc=T('先把每个 2×2 区域池化为一个数，再与粗尺度 [1,2,3,4] 的对应位置融合。高亮区显示同一片图像。','Pool every 2×2 region and mix it with the corresponding value from the coarse grid [1,2,3,4]. Highlighted cells cover the same region.');
  R('同一位置在不同尺度上如何对齐？|Align and fuse matching regions',f(p)+' × '+f(v[j])+' + '+f(1-p)+' × '+(j+1)+' = '+f(p*v[j]+(1-p)*(j+1)));break}

 default:throw Error(id);
 }
 return {title,desc:desc||notes[id]?.[lang],controls,read,svg:'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 228" role="img" aria-label="'+esc(title)+'">'+svg+'</svg>'}
}
const kinds={F01:'mean',F02:'dot'}
const plot=(id,lang,v=[])=>kinds[id]?art(kinds[id],lang,v):id.startsWith('F')&&!['F04','F11','F03','F07','F08','F09'].includes(id)?labGraph({dataset:{id}},lang,v):figure(id,lang,v)


// Reader adapter. The controls keep focus while the SVG is replaced on each edit.
const styles=`
.qkv-lab{min-width:0;container-type:inline-size;font:14px/1.5 var(--ui,system-ui,sans-serif);color:#edeafa}
.qkv-lab *{box-sizing:border-box}
.qkv-lab .ql-heading{display:flex;gap:11px;align-items:baseline;line-height:1.45;font-weight:550;font-size:16px;margin:0 0 11px}
.qkv-lab .ql-heading span{flex:none;font:14px var(--mono,monospace);color:#8ce5ca}
.qkv-lab .ql-body{padding:18px 21px 17px;background:#232241;border:1px solid #58547a;border-radius:11px}
.qkv-lab .ql-actions{display:flex;gap:18px;align-items:start}
.qkv-lab .ql-controls{flex:auto;min-width:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,126px),1fr));gap:12px 20px}
.qkv-lab .ql-group{min-width:0;display:flex;flex-direction:column;justify-content:space-between;gap:5px;color:#d1cfee;font-size:13px;line-height:1.5}
.qkv-lab .ql-caption{display:flex;gap:6px;align-items:baseline;justify-content:space-between;overflow-wrap:anywhere}
.qkv-lab output{color:#ffd477;font:14px var(--mono,monospace)}
.qkv-lab input[type=range]{width:100%;min-width:0;display:block;padding:0;margin:0;height:25px;accent-color:#8ce5ca;cursor:pointer}
.qkv-lab button{font:13px/1.4 var(--ui,system-ui,sans-serif);color:#dcd9f2;border:1px solid #57547d;border-radius:5px;background:#2e2c50;cursor:pointer;min-height:28px;padding:4px 8px}
.qkv-lab button:hover{background:#434068}
.qkv-lab .ql-reset{white-space:nowrap;border-color:transparent;background:none;color:#c6b5ff;padding:3px;display:flex;align-items:center;gap:5px}
.qkv-lab .ql-reset:hover{color:#fff}
.qkv-lab .ql-set{display:flex}
.qkv-lab .ql-set button{flex:auto;border-radius:0;min-width:0;padding:2px 4px;min-height:26px;font:14px var(--mono,monospace)}
.qkv-lab .ql-set button:first-child{border-radius:5px 0 0 5px}
.qkv-lab .ql-set button:last-child{border-radius:0 5px 5px 0}
.qkv-lab .ql-set button[aria-pressed=true]{background:#42446a;color:#a3f4d9;border-color:#8ce5ca}
.qkv-lab :focus-visible{outline:2px solid #ffd477;outline-offset:2px;z-index:1}
.qkv-lab .ql-view{margin:17px 0;overflow:auto;scrollbar-width:thin;scrollbar-color:#666290 #232241}
.qkv-lab .ql-view svg{width:100%;height:auto;display:block;max-width:780px;min-width:470px;margin:0 auto;font-family:var(--ui,system-ui,sans-serif);font-variant-numeric:tabular-nums}
.qkv-lab .ql-view [data-row]{cursor:pointer}
.qkv-lab .ql-view [data-row]:hover{filter:brightness(1.18)}
.qkv-lab .ql-read{padding-top:12px;border-top:1px solid #4b496b;line-height:1.6;color:#96ecd4;white-space:pre-wrap;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.qkv-lab .ql-note{font:14px/1.75 var(--ui,system-ui,sans-serif);color:#c6c4df;margin-top:10px}
.qkv-lab .ql-swipe{display:none}
@container(max-width:520px){
 .qkv-lab .ql-body{padding:14px 12px}
 .qkv-lab .ql-swipe{display:block;color:#bbb7db;font-size:12px;text-align:right;margin:10px 0 0}
 .qkv-lab .ql-view{margin:9px 0 13px}
 .qkv-lab .ql-controls{gap:9px 14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,108px),1fr))}
 .qkv-lab .ql-reset span{display:none}
 .qkv-lab .ql-actions{gap:8px}
 .qkv-lab .ql-set button{min-height:31px}
}
@media print{.qkv-lab .ql-view svg{min-width:0}.qkv-lab .ql-reset,.qkv-lab .ql-swipe{display:none}.qkv-lab{break-inside:avoid;print-color-adjust:exact}}
`;
window.mountPlot=function mountPlot(plotId,el,zh){
 const doc=el.ownerDocument;
 if(!doc.getElementById('qkv-lab-css')){
   const sheet=doc.createElement('style');sheet.id='qkv-lab-css';sheet.textContent=styles;doc.head.append(sheet);
 }
 const T=(z,e)=>zh?z:e,lang=zh?0:1,initial=plot(plotId,lang);
 const defaults=initial.controls.map(c=>c.v);
 const root=doc.createElement('div');
 root.className='qkv-lab';
 const make=(part,parent,cls,value)=>{
   const x=doc.createElement(part);if(cls)x.className='ql-'+cls;
   if(value!=null)x.textContent=value;parent.append(x);return x;
 };
 const head=make('div',root,'heading');
 const number=el.dataset.number;
 make('span',head,null,number?T('图 ','Fig. ')+number:T('图解','Lab'));
 const plotTitle=make('div',head,null,initial.title);
 const body=make('div',root,'body');
 body.setAttribute('role','group');body.setAttribute('aria-label',initial.title);
 const actions=make('div',body,'actions');
 const controls=make('div',actions,'controls');
 const reset=make('button',actions,'reset');
 reset.type='button';reset.title=T('重置','Reset');reset.setAttribute('aria-label',reset.title);
 reset.innerHTML='<svg width="15" height="15" viewBox="0 0 18 18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 2v5h5"/><path d="M3 7a6.3 6.3 0 1 1 0 5"/></svg>';
 make('span',reset,null,reset.title);
 make('div',body,'swipe',T('左右滑动查看全图 ↔','Scroll across the diagram ↔'));
 const view=make('div',body,'view');
 view.setAttribute('role','region');view.setAttribute('aria-label',initial.title);view.tabIndex=0;
 const read=make('div',body,'read');read.setAttribute('aria-live','polite');
 const note=make('div',root,'note');
 const state=defaults.slice();
 const update=(i,v)=>{
   state[i]=v;render(plot(plotId,lang,state));
 };
 const widgets=initial.controls.map(({name,min,max,step=1},i)=>{
   const buttons=step===1&&max-min<=3;
   const group=make(buttons?'div':'label',controls,'group');
   const label=make('span',group,'caption',name);
   if(buttons){
     group.setAttribute('role','group');group.setAttribute('aria-label',name);
     const set=make('div',group,'set');
     const options=seq(max-min+1).map(k=>{
       const numeric=['F13','F212','F24','F25','F72','E27','E31'];
       const toggle=min===0&&max===1&&!numeric.includes(plotId);
       const choice=make('button',set,null,toggle?(k?T('是','Yes'):T('否','No')):k+min);
       choice.type='button';
       choice.addEventListener('click',()=>update(i,min+k));return choice;
     });
     return v=>options.forEach((b,j)=>b.setAttribute('aria-pressed',String(j+min===v)));
   }
   const result=make('output',label);
   const input=make('input',group);input.type='range';
   input.min=min;input.max=max;input.step=step;input.setAttribute('aria-label',name);
   input.addEventListener('input',()=>update(i,Number(input.value)));
   return v=>{input.value=v;result.textContent=String(v)};
 });
 function render(data){
   plotTitle.textContent=data.title;
   body.setAttribute('aria-label',data.title);view.setAttribute('aria-label',data.title);
   widgets.forEach((write,i)=>write(state[i]));
   view.innerHTML=data.svg;
   read.textContent=data.read;
   note.textContent=data.desc;note.hidden=!data.desc;
 }
 view.addEventListener('click',e=>{
   const row=e.target.closest('[data-row]');
   if(row)update(0,Number(row.dataset.row));
 });
 reset.addEventListener('click',()=>{state.splice(0,state.length,...defaults);render(initial)});
 render(initial);el.replaceChildren(root);
};


})();
