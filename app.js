'use strict'
const $ = (s,p=document)=>p.querySelector(s)
const $$ = (s,p=document)=>[...p.querySelectorAll(s)]
const icon = name=>'<svg aria-hidden="true"><use href="#'+name+'"/></svg>'
const root=document.documentElement
const read=k=>{try{return localStorage.getItem('mc-'+k)}catch{return null}}
const save=(k,v)=>{try{localStorage.setItem('mc-'+k,v)}catch{}}
let zh=read('language')==='zh',dark=read('theme')==='dark'
const tr=(a,b)=>zh?b:a
const pairs=[
 ['0066','Lanterns','灯笼'],['0687','Gold filigree','金色面饰',46.53,67.56],['0178','Castle','城堡'],
 ['0600','Breaking wave','海浪'],['0109','Fur texture','毛发纹理',55.90,69.53],['0553','Clouds','云端',47.60,73.53],
 ['0505','Silhouettes','剪影'],['0381','Monochrome portrait','黑白肖像',49.87,70.79],['0594','Glass towers','玻璃幕墙']
]
let start=0,mode='split',table='main',version='revision'
const capacity=()=>matchMedia('(max-width:680px)').matches?1:matchMedia('(max-width:850px)').matches?2:3
let count=capacity()
const choose=(group,button)=>$$('button',group).forEach(b=>b.setAttribute('aria-pressed',String(b===button)))
function bind(group,fn){
 group.onclick=e=>{
  const b=e.target.closest('button')
  if(!b)return
  choose(group,b)
  fn(b.dataset)
 }
}

// Project two warped sample grids onto the margins of the title.
function field(){
 const c=$('#field'),w=c.clientWidth,h=c.clientHeight,dpr=Math.min(2,devicePixelRatio)
 c.width=w*dpr;c.height=h*dpr
 const ctx=c.getContext('2d')
 ctx.scale(dpr,dpr)
 const tiny=w<700, span=tiny?w*.24:Math.max(w*.235,(w-690)/2)
 for(let side=0;side<2;side++){
  ctx.save()
  if(side){ctx.translate(w,0);ctx.scale(-1,1)}
  const fade=ctx.createLinearGradient(0,0,span,0)
  const rgb=side?'112,84,252':'19,134,255'
  const tint=(a)=>'rgba('+rgb+','+a*(tiny?.46:1)*(dark?1.22:1)+')'
  fade.addColorStop(0,tint(.42));fade.addColorStop(.38,tint(.20));fade.addColorStop(.8,tint(.027));fade.addColorStop(1,tint(0))
  ctx.strokeStyle=fade;ctx.fillStyle=fade
  const pt=(u,v)=>{
   const phase=side?.92:0
   const y=.49+(.19-.08*u)*Math.sin(u*6.5-1+v*2+phase)+.38*v+.18*u+.052*Math.cos(v*4+u*7)
   return [span*u,h*(tiny?.08+.46*y:y)]
  }
  for(let j=0;j<=38;j++){
   const v=j/38-.5
   ctx.lineWidth=.8;ctx.beginPath()
   for(let i=0;i<=150;i++)ctx.lineTo(...pt(i/150,v))
   ctx.stroke()
  }
  for(let i=0;i<52;i++){
   const u=i/52
   ctx.beginPath();ctx.lineWidth=.42
   for(let j=0;j<=38;j++)ctx.lineTo(...pt(u,j/38-.5))
   ctx.stroke()
   for(let j=0;j<=38;j+=2){
    const [x,y]=pt(u,j/38-.5)
    ctx.beginPath();ctx.arc(x,y,((i*17+j*37)%13===0?2.1:.88),0,Math.PI*2);ctx.fill()
   }
  }
  ctx.restore()
 }
}
new ResizeObserver(field).observe($('#overview'))

const modal=$('#modal'),focusArea=$('#focus')
function show(title,large){
 modal.classList.toggle('large',large)
 $('#modalTitle').textContent=title
 $('#modalInfo').textContent=''
 focusArea.replaceChildren()
 focusArea.style.display='block'
 modal.showModal()
}
$('#dismiss').onclick=()=>modal.close()
modal.onclick=e=>{
 const r=modal.getBoundingClientRect()
 if(e.target===modal&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))modal.close()
}
modal.onclose=()=>focusArea.replaceChildren()
function frame(data,expanded=false,pos=50){
 const [id,en,cn,a,b]=data,title=tr(en,cn)
 const path='assets/'+id+'-'
 const f=document.createElement('div')
 f.className='frame'
 const difference=mode==='diff'
 if(difference){
  f.innerHTML='<img class="residual" src="'+path+'absdiff_rgb.png" alt="'+title+' '+tr('absolute difference','绝对差异')+'"><span class="tag left">'+tr('Difference ×4','差异 ×4')+'</span>'
 }else{
  f.innerHTML='<img src="'+path+'output.png" alt="MarkCleaner · '+title+'"><img class="original" src="'+path+'input.png" alt="'+tr('Watermarked','水印输入')+' · '+title+'"><span class="tag left">'+tr('Watermarked','水印输入')+'</span><span class="tag right">MarkCleaner</span><div class="divider"><b>'+icon('drag')+'</b></div><input type="range" min="0" max="100" value="'+pos+'" aria-label="'+tr('Compare input and output','对比输入与输出')+' · '+title+'">'
  const input=$('input',f)
  input.oninput=()=>{
   f.style.setProperty('--x',input.value+'%')
   input.setAttribute('aria-valuetext',input.value+'% '+tr('watermarked input','水印输入'))
   $('.left',f).hidden=input.value<30
   $('.right',f).hidden=input.value>70
  }
  input.oninput()
 }
 if(!expanded){
  const btn=document.createElement('button')
  btn.className='enlarge'
  btn.setAttribute('aria-label',tr('Enlarge','放大')+' · '+title)
  btn.innerHTML=icon('expand')
  btn.onclick=()=>{
   show(title+' · TreeRing',false)
   focusArea.append(frame(data,true,$('input',f)?.value))
   $('#modalInfo').textContent=difference?tr('Absolute RGB difference at 4× brightness. Bright areas indicate larger changes.','RGB 逐通道绝对差异放大 4 倍。越亮表示变化越大。'):a?tr('TreeRing distance was '+a.toFixed(2)+' before processing and '+b.toFixed(2)+' after. The detector flags distances at or below 66.35.','TreeRing 检测距离由 '+a.toFixed(2)+' 变为 '+b.toFixed(2)+'。距离不超过 66.35 时判为检出。'):tr('Drag the divider to inspect local changes at 512 × 512 resolution.','拖动分隔线，在 512 × 512 原始图像中查看局部变化。')
  }
  f.append(btn)
 }
 return f
}
function gallery(){
 const group=Math.floor(start/count)
 $('#photos').replaceChildren(...pairs.slice(start,start+count).map(d=>frame(d)))
 $('#hint').textContent=mode==='diff'?tr('Absolute RGB differences amplified 4×. Brighter pixels indicate larger changes.','RGB 绝对差异放大 4 倍。像素越亮表示变化越大。'):tr('Drag a divider to compare each TreeRing input with its MarkCleaner output.','拖动分隔线，对比 TreeRing 水印输入和 MarkCleaner 输出。')
 $('#pages').replaceChildren()
 for(let i=0;i<Math.ceil(pairs.length/count);i++){
  const b=document.createElement('button')
  b.setAttribute('aria-label',tr('Examples, page ','样例，第 ')+(i+1))
  b.setAttribute('aria-current',i===group)
  b.onclick=()=>{start=i*count;gallery();$('#pages [aria-current=true]').focus({preventScroll:true})}
  $('#pages').append(b)
 }
}
bind($('#view'),d=>{mode=d.mode;gallery()})
$$('[data-step]').forEach(b=>b.onclick=()=>{
 const n=Math.ceil(pairs.length/count)
 start=((start/count+Number(b.dataset.step)+n)%n)*count
 gallery()
})
addEventListener('resize',()=>{
 if(count!==capacity()){count=capacity();start=Math.floor(start/count)*count;gallery()}
})

const captions={
 pipeline:['The mask-guided encoder extracts features. A Gaussian decoder predicts color, covariance, opacity and position for rendering. Only the inference path runs at test time.','掩码引导的编码器提取特征，高斯解码器预测颜色、协方差、不透明度和位置，随后渲染图像。测试时仅使用右侧推理流程。'],
 phase:['Clean, watermarked and transformed images, from left to right. The bottom row shows how geometric changes disrupt the phase pattern while the amplitude spectrum remains similar.','从左到右依次为无水印图、水印图与几何变换后的图。底行显示相位结构发生变化，中间一行的幅度谱仍较为相似。'],
 teaser:['Reconstruction can retain the watermark, while regeneration can change the subject. MarkCleaner tests whether a small change in geometry is enough to disrupt verification.','重建可能保留水印，再生成可能改变主体。MarkCleaner 探索了仅靠微小几何变化干扰水印验证的可行性。'],
 result:['The last two columns compare MarkCleaner with the watermarked input across TreeRing, RingID, VINE and T2SMark.','最后两列对比了 MarkCleaner 输出与对应的水印输入，覆盖 TreeRing、RingID、VINE 和 T2SMark。'],
 '0636_zoom':['In this VINE example, the snowboarder retains the same pose. The jacket edges shift in the matching crops. The difference views amplify these changes by 4×.','VINE 示例中滑雪者的姿态基本不变，对应裁剪区域内的衣服边缘出现位移。差异图放大了 4 倍。'],
 visable:['For visible marks, a user supplies a mask over the affected region. The examples cover tiled, spot and block watermarks.','对于可见水印，用户需提供水印区域掩码。示例展示了平铺、局部和块状水印。'],
 ablation:['In the ablation study, removing geometric augmentation raised detection from 0.1% to 100%. Removing content alignment visibly changed the scene.','消融实验中，去掉几何增强后检出率从 0.1% 升至 100%。去掉内容对齐后，场景出现明显失真。']
}
function drawFigure(box){
 const tab=$('[aria-pressed=true]',box),key=tab.dataset.fig
 const keys=key==='phase'?['Preliminary_no_w','Preliminary_w','Preliminary_w_shift']:[key]
 const sheet=document.createElement('button')
 sheet.className='sheet'
 sheet.setAttribute('aria-label',tr('Enlarge ','放大')+tab.textContent)
 if(keys.length>1)sheet.style.cssText='display:grid;grid-template-columns:repeat(3,1fr);gap:5px'
 keys.forEach((k,i)=>{
  const img=new Image()
  img.loading='lazy';img.src='assets/'+k+'.png'
  img.style.aspectRatio=({pipeline:'2600/868',teaser:'1600/609',result:'1600/694','0636_zoom':'1600/1197',visable:'1600/528',ablation:'1600/981'})[key]||'760/1406'
  img.alt=key==='phase'?tr(['Clean','Watermarked','Transformed'][i],['无水印','水印','变换后'][i]):tab.textContent
  sheet.append(img)
 })
 sheet.insertAdjacentHTML('beforeend','<span class="enlarge">'+icon('expand')+'</span>')
 sheet.onclick=()=>{
  show(tab.textContent,true)
  focusArea.style.display=keys.length>1?'flex':'block'
  $$('img',sheet).forEach(el=>{
   const img=el.cloneNode()
   img.loading='eager'
   if(keys.length>1)img.style.cssText='width:33.33%;object-fit:contain;cursor:auto'
   else img.onclick=()=>img.classList.toggle('zoom')
   focusArea.append(img)
  })
  $('#modalInfo').textContent=tr(...captions[key])
 }
 const caption=document.createElement('figcaption')
 caption.textContent=tr(...captions[key])
 $('figure',box).replaceChildren(sheet,caption)
}
$$('.figurearea').forEach(box=>bind($('.seg',box),()=>drawFigure(box)))
const baselines={"JPEG Compression": [0.3, 24.3, 100.0, 100.0, 4.0, 100.0, 100.0, 68.3, 8.3, 100.0, 98.0, 100.0],
"Crop and Scale": [0.7, 92.7, 3.3, 1.3, 80.0, 0.3, 0.0, 90.0, 0.0, 1.0, 7.0, 15.3],
"Gaussian Blur": [35.7, 98.7, 100.0, 100.0, 69.3, 100.0, 100.0, 80.0, 59.3, 100.0, 100.0, 100.0],
"Gaussian Noise": [0.0, 1.0, 98.7, 100.0, 6.9, 100.0, 98.7, 2.3, 0.0, 99.3, 10.3, 98.7],
"Color Jitter": [6.1, 51.7, 92.7, 95.3, 27.8, 99.0, 95.3, 75.7, 24.7, 96.0, 92.7, 100.0],
"Rotation": [0.0, 97.3, 0.0, 1.0, 98.7, 0.7, 0.0, 71.3, 0.0, 100.0, 10.3, 6.0],
"Translation": [0.3, 98.0, 25.5, 1.3, 82.2, 2.7, 0.0, 9.0, 0.0, 1.3, 8.7, 5.7],
"VAE-B": [0.0, 76.0, 100.0, 100.0, 15.7, 100.0, 100.0, 99.3, 19.0, 100.0, 100.0, 100.0],
"VAE-C": [0.0, 41.0, 100.0, 99.7, 17.3, 100.0, 100.0, 99.7, 12.3, 100.0, 99.0, 100.0],
"DA": [0.0, 0.3, 4.3, 45.0, 47.7, 100.0, 99.3, 99.7, 0.0, 92.7, 80.0, 100.0],
"CtrlRegen+": [0.3, 3.0, 19.7, 83.3, 11.0, 100.0, 100.0, 98.7, 0.1, 98.0, 43.7, 100.0],
"UnMarker": [1.0, 97.3, 99.0, 0.7, 99.7, 100.0, 1.7, 100.0, 1.0, 46.0, 9.7, 3.3],
"IRA": [0.0, 1.9, 2.5, 1.6, 17.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
"NFPA": [0.0, 3.0, 1.3, 1.3, 8.7, 0.3, 0.0, 87.3, 0.3, 3.0, 15.3, 36.7]}
const rows={
 main:[['DwtDct',80,.3],['SSL',100,0],['StegaStamp',100,1],['VINE',100,6.3],['WOFA',97.7,.2],['Gaussian Shading',100,.3],['T2SMark',100,.3],['GaussMarker',99.7,.4],['TreeRing',100,.1],['RingID',100,6.3],['HSTR',100,5.1],['HSQR',100,2.2]],
 transfer:[['WMAR<small>Anole-7B</small>',98.3,1.6],['Spherical Watermark<small>FLUX.1-dev</small>',100,.3]],
 defense:[['Direct extraction','直接提取',1.7],['Geometry-trained repair','几何变换训练的修复器',29.7],['MarkCleaner-aware repair','针对 MarkCleaner 训练的修复器',100]]
}
const explain={
 transfer:['The same model was tested without retraining on an autoregressive generator and a rectified-flow generator. These two tests are separate from the 12-scheme average.','同一模型未经重新训练，直接在自回归和整流流生成器上测试。这两组结果未计入 12 种水印的平均值。'],
 defense:['On RoSteALS, a repair network trained on MarkCleaner outputs restored detection to 100%. This experiment shows that watermark information can remain recoverable even when direct verification fails.','在 RoSteALS 上，使用 MarkCleaner 输出训练的修复网络把检出率恢复至 100%。这表明即使直接验证失败，水印信息仍可能恢复。']
}
for(const name of Object.keys(baselines))$('#baseline').add(new Option(name,name))
$('#baseline').onchange=plot
// Mean TPR values from the manuscript use the unrounded per-scheme observations.
const reportedMeans={'JPEG Compression':66.9,'Crop and Scale':24.3,'Gaussian Blur':86.9,'Gaussian Noise':51.3,'Color Jitter':71.4,Rotation:32.1,Translation:19.6,'VAE-B':75.8,'VAE-C':72.4,DA:55.8,'CtrlRegen+':54.8,UnMarker:46.6,IRA:1.9,NFPA:13.1}
function plot(){
 const defense=table==='defense'
 $('#ref').hidden=table!=='main'
 const ref=table==='main'?$('#baseline').value:''
 const lead=$('#results .lead')
 if(defense)lead.textContent=tr('Can a detector recover the watermark? On RoSteALS, direct extraction identified 1.7% of MarkCleaner outputs. We tested two ways to train a repair network at the same 1% false-positive rate.','水印信息还能恢复吗？在 RoSteALS 上，直接提取的检出率为 1.7%。实验固定 1% 的误报率，对比两种修复网络训练方式。')
 else if(table==='transfer')lead.textContent=tr('We also tested MarkCleaner on images from Anole-7B and FLUX.1-dev. At a 1% false-positive rate, detection fell below 2% on both generators.','我们还测试了 Anole-7B 和 FLUX.1-dev 生成的图像。固定 1% 误报率时，两种生成器的水印检出率都降至 2% 以下。')
 else if(ref)lead.textContent=tr('Across 12 watermark schemes, the mean detection rate was '+reportedMeans[ref].toFixed(1)+'% for '+ref+' and 1.9% for MarkCleaner. Each scheme used 1,000 watermarked images at a 1% false-positive rate.','12 种水印的平均检出率分别为 '+ref+' 的 '+reportedMeans[ref].toFixed(1)+'% 和 MarkCleaner 的 1.9%。每种方案使用 1,000 张水印图，误报率固定为 1%。')
 else lead.textContent=tr(lead.dataset.en,lead.dataset.cn)
 const first=defense?tr('RoSteALS repair','RoSteALS 修复方式'):tr('Watermark','水印方案')
 const left=defense?tr('Direct','直接提取'):ref||tr('Input','原始输入')
 const right=defense?tr('Repaired','修复后'):'MarkCleaner'
 const fmt=n=>n.toFixed(1)+'%'
 function line(label,pre,post,group=''){
  const delta=post-pre
  const change=(Math.abs(delta)<.05?'':delta<0?'−':'+')+Math.abs(delta).toFixed(1)
  const track='<td class="strip" aria-hidden="true"><div class="scale" style="--a:'+pre+'%;--b:'+post+'%"><i></i><b></b></div></td>'
  return '<tr class="'+group+'"><th scope="row">'+label+'</th>'+track+'<td>'+fmt(pre)+'</td><td class="ours">'+fmt(post)+'</td><td class="change">'+change+'</td></tr>'
 }
 const head='<thead><tr><th scope="col">'+first+'</th><th class="strip" aria-hidden="true"><div class="ruler"><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div></th><th scope="col"><i class="key"></i>'+left+'</th><th scope="col" class="ours"><i class="key"></i>'+right+'</th><th scope="col" class="change">'+tr('Change','变化')+' <small>'+tr('(pp)','(百分点)')+'</small></th></tr></thead>'
 const body=rows[table].map(([label,pre,post],i)=>{
  if(defense&&i===0)return ''
  return line(defense?tr(label,pre):label,defense?1.7:ref?baselines[ref][i]:pre,post,table==='main'&&i===5?'boundary':'')
 }).join('')
 const foot=table==='main'?'<tfoot>'+line(tr('Mean','平均值'),ref?reportedMeans[ref]:98.1,1.9)+'</tfoot>':''
 $('#plot').innerHTML='<table aria-label="'+tr('Detection rates at one percent false positive rate','误报率为 1% 时的检出率')+'">'+head+'<tbody>'+body+'</tbody>'+foot+'</table>'
 $('#explain').textContent=table==='main'?tr('The first five schemes embed watermarks after generation, the other seven during generation. Change is in percentage points (pp).','前五种方案在生成后嵌入水印，后七种在生成过程中嵌入。变化以百分点计。'):tr(...explain[table])
}
bind($('#datasets'),d=>{table=d.table;plot()})
const bib={
 revision:`@unpublished{kong2026markcleaner,
  title = {{MarkCleaner}: Watermark Attack via Micro-Geometric Perturbation},
  author = {Kong, Xiaoxi and Yuan, Jieyu and Chen, Pengdi and Zhang, Yuanlin
            and Cai, Zhanchuan and Li, Chongyi and Li, Bin},
  year = {2026},
  note = {Revised manuscript, December 2026}
}`,
 preprint:`@misc{kong2026markcleanerhighfidelitywatermarkremoval,
  title = {{MarkCleaner}: High-Fidelity Watermark Removal via Imperceptible Micro-Geometric Perturbation},
  author = {Kong, Xiaoxi and Yuan, Jieyu and Chen, Pengdi and Zhang, Yuanlin
            and Li, Chongyi and Li, Bin},
  year = {2026},
  eprint = {2602.01513},
  archivePrefix = {arXiv},
  primaryClass = {eess.IV},
  url = {https://arxiv.org/abs/2602.01513}
}`
}
let copyTimer
function resetCopy(){clearTimeout(copyTimer);$('#copy span').textContent=tr('Copy BibTeX','复制 BibTeX')}
bind($('#versions'),d=>{version=d.version;$('#bib').textContent=bib[version];resetCopy()})
$('#copy').onclick=async()=>{
 let done=false
 try{await navigator.clipboard.writeText(bib[version]);done=true}
 catch{
  const selection=getSelection(),r=document.createRange()
  r.selectNodeContents($('#bib'));selection.removeAllRanges();selection.addRange(r)
  try{done=document.execCommand('copy')}catch{}
  if(done)selection.removeAllRanges()
 }
 clearTimeout(copyTimer)
 $('#copy span').textContent=done?tr('Copied','已复制'):tr('Select and copy','请手动复制')
 copyTimer=setTimeout(resetCopy,2000)
}
function render(){
 root.lang=zh?'zh-CN':'en'
 $$('[data-cn]').forEach(n=>{n.dataset.en??=n.textContent;n.textContent=tr(n.dataset.en,n.dataset.cn)})
 $('#language').setAttribute('aria-label',tr('切换到中文','Switch to English'))
 $('#theme').setAttribute('aria-label',tr('Toggle dark mode','切换深色模式'))
 $('#hamburger').setAttribute('aria-label',tr('Menu','菜单'))
 $('#dismiss').setAttribute('aria-label',tr('Close','关闭'))
 $$('[data-step]').forEach((el,i)=>el.setAttribute('aria-label',i?tr('Next examples','下一组样例'):tr('Previous examples','上一组样例')))
 $('#bib').textContent=bib[version]
 gallery();plot();$$('.figurearea').forEach(drawFigure)
}
function theme(){
 root.classList.toggle('dark',dark)
 $('#theme').innerHTML=icon(dark?'sun':'moon')
 $('#theme').setAttribute('aria-pressed',String(dark))
 field()
}
$('#theme').onclick=()=>{dark=!dark;save('theme',dark?'dark':'light');theme()}
$('#language').onclick=()=>{zh=!zh;save('language',zh?'zh':'en');render()}
function menu(on){
 $('#links').classList.toggle('open',on)
 $('#hamburger').setAttribute('aria-expanded',String(on))
 $('#hamburger').innerHTML=icon(on?'close':'menu')
}
$('#hamburger').onclick=()=>menu(!$('#links').classList.contains('open'))
document.addEventListener('click',e=>{if($('#links').classList.contains('open')&&!e.composedPath().includes(document.getElementById("hamburger")))menu(false)})
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)})
const links=$$('nav a')
function section(){
 const active=window.innerHeight+scrollY>=document.documentElement.scrollHeight-3?links.at(-1):links.filter(a=>$(a.hash).getBoundingClientRect().top<=130).at(-1)
 links.forEach(a=>a.classList.toggle('active',a===active))
}
addEventListener('scroll',section,{passive:true})
render();theme();section()
