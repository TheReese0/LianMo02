// Local autoregressive log-linear language model. Cross-entropy is paid only on response characters and EOS.
// The context representations are sparse one-hot combinations of the prefix and prompt. No answer lookup.
function microEngine(){
 const seed=[
 ["我不确定能不能做","可以列出优点和缺点，再做决定。"],
 ["汇报卡住，很难过","建议你先总结原因，再制定改进计划。"],
 ["今天很委屈","可以试着调整一下心情。"],
 ["资料中有时间吗","请参考资料中的安排。"],
 ["帮我想个办法","建议你先了解情况，明确目标，再一步步行动。"],
 ["我的项目值得做吗","这个问题需要结合实际情况分析。"],
 ["我要参加面试，怎么准备","先准备一份自我介绍，再安排模拟面试。"],
 ["模型答错问题","可以先检查训练数据。"],
 ["能确定什么时候上线吗","请以正式公告为准。"],
 ["我想听建议","先把自己的想法写下来，再选一个方向。"],
 ["帮我修改这句话","可以，先看看要修改的内容。"],
 ["报名人数增加，能说明什么","可以从多个角度进行综合评估。"],
 ["我只想说说","好的，你可以详细说说。"],
 ["我想做社区，朋友都支持","建议先做市场调研。"],
 ["试读点赞很多，要不要做群聊","可以考虑增加互动功能。"],
 ["最近工作有压力","可以适当休息。"]
 ].map(([q,a])=>({q,a}));
 const chars=s=>Array.from(s||'');
 function query(e){
  const part=(s,prefix,scale)=>{
    let x=chars(s.toLowerCase().replace(/[^\p{L}\p{N}]/gu,'')).slice(-150),keys=new Set();
    for(let i=0;i<x.length;i++)for(let n=1;n<=3&&i+n<=x.length;n++)keys.add(prefix+x.slice(i,i+n).join(''));
    return [...keys].map(k=>[k,scale/Math.sqrt(keys.size)*(k.length===2?.85:1.15)])
  }
  // Lexical prompt features are inputs only. They do not carry responses or labels.
  const groups=['今天|刚才|刚刚','不想听|只想|先别|别分析|别指导|不想被|请听|别给|不想看|想吐槽|借个耳朵|陪我|别讲|听我说','马上|直接|不要反问|别反问|别再问|给结论|只告诉|只回答|别问','上线|开放|上线时间|发布日期|发布|什么时候','今年|几号|几点|哪天|周几|时间|日程','一定|肯定|就说|就当|保证|夸我','试点|推出|做不做|要不要|值得做|开发','简历|面试|求职|应聘|投了|没回|招聘','付费|付钱|定价|价格','紧张|难受|委屈|否定|难过|被批评|受挫|伤心','代表性|样本|发放|问卷','修改|改成|改短|替换|换成','那条|那个|之前的|另一版','可以证明|能证明|说明|意味着|可以认为|是否表示','几个|几位|多少|几人|多少人'];
  let cues=groups.flatMap((g,i)=>new RegExp(g).test(e.q)?[['intent'+i,1.55]]:[]);
  return [...cues,...part(e.q,'?',3.8),...part((e.ctx||'').slice(0,120),'#',1.8),...part((e.prev||[]).join(' '),'~',1.3)]
 }
 function features(q,h){
  let f=[['=',.19]];
  if(!h.length)f.push(['^',.72]);
  for(let k=1;k<=Math.min(5,h.length);k++)f.push([':'+h.slice(-k).join(''),[0,.62,1.25,1.46,1.42,1.18][k]]);
  if(h.length>0&&h.length<=2)f.push(['^:'+h.join(''),1.1]);
  if(h.length<3)for(let [key,v] of q)f.push([key,v*(h.length===0?1:.33)]);
  return f
 }
 function build(rows){
  let vocab=['<END>','<UNK>',...new Set(seed.concat(rows).flatMap(e=>chars(e.a)))];
  if(vocab.length>2400||rows.reduce((n,e)=>n+chars(e.a).length,0)*vocab.length>3100000)
    throw Error('超过轻量模型的内存预算，请缩短回答、减少训练条数，或改用 Qwen。');
  return {vocab,base:new Map(),delta:new Map()}
 }
 function step(m,adapt,f,y,grad){
   let V=m.vocab.length,z=new Float64Array(V);
   for(let [key,v] of f){
     let a=m.base.get(key),b=adapt&&m.delta.get(key);
     if(a)for(let k=0;k<V;k++)z[k]+=a[k]*v;
     if(b)for(let k=0;k<V;k++)z[k]+=b[k]*v;
   }
   let hi=-Infinity,top=0;
   for(let k=0;k<V;k++)if(z[k]>hi){hi=z[k];top=k}
   if(y===null){z[1]=-Infinity;return z}
   let target=z[y],sum=0;
   for(let k=0;k<V;k++)sum+=(z[k]=Math.exp(z[k]-hi));
   if(grad){
     for(let k=0;k<V;k++)z[k]/=sum;z[y]-=1;
     for(let [key,v] of f){
       let w=grad.get(key);if(!w){w=new Float32Array(V);grad.set(key,w)}
       for(let k=0;k<V;k++)w[k]+=z[k]*v
     }
   }
   return hi+Math.log(sum)-target
 }
 function loss(m,adapt,rows,lr=0,batch=1){
   let sum=0,n=0,g=lr?new Map():null,token=new Map(m.vocab.map((s,i)=>[s,i])),dest=adapt?m.delta:m.base;
   for(let i=0;i<rows.length;i++){
     let e=rows[i],q=query(e),h=[];
     for(let c of [...chars(e.a),'<END>']){
       // Correct prefix (teacher forcing). No user-token loss.
       let y=token.get(c)??1;
       sum+=step(m,adapt,features(q,h),y,g);n++;h.push(c)
     }
     if(g&&((i+1)%batch===0||i+1===rows.length)){
       let size=i%batch+1;
       for(let [key,grad] of g){
         let w=dest.get(key);if(!w){w=new Float32Array(m.vocab.length);dest.set(key,w)}
         for(let k=0;k<w.length;k++)w[k]-=lr*grad[k]/size
       }
       g.clear()
     }
   }
   return sum/n
 }
 function fit(d,send=()=>{}){
   let {train,valid,config:c}=d,m=build(train);
   send({stage:'在独立语料上训练初始模型',epoch:0});
   for(let i=0;i<9;i++)loss(m,false,seed,.31,1);
   let hist=[],best=Infinity,bestEpoch=0,bestWeights;
   for(let i=0;i<=c.epochs;i++){
     if(i)loss(m,true,train,c.lr,c.batch);
     let tr=loss(m,true,train),va=loss(m,true,valid);
     if(!Number.isFinite(tr+va))throw Error('损失异常，请降低学习率。');
     hist.push({epoch:i,train:tr,valid:va});
     if(i>0&&va<best){best=va;bestEpoch=i;bestWeights=new Map([...m.delta].map(([k,a])=>[k,a.slice()]))}
     send({stage:i?'正在微调生成模型':'记录第 0 轮基线',epoch:i,history:hist.slice(),bestEpoch});
   }
   m.delta=bestWeights;
   return {m,history:hist,bestEpoch,trainable:m.delta.size*m.vocab.length}
 }
 function generate(m,e,adapt,limit=90){
   let q=query(e),h=[];
   for(let i=0;i<limit;i++){
     let z=step(m,adapt,features(q,h),null),best=-Infinity,k=0;
     if(i===0)z[0]=-Infinity;
     for(let j=0;j<z.length;j++)if(z[j]>best){k=j;best=z[j]}
     if(k===0)break;
     let c=m.vocab[k];h.push(c);
     if(h.length>10&&h.slice(-5).join('')===h.slice(-10,-5).join(''))break;
   }
   return h.join('')
 }
 return {build,loss,fit,generate,query}
}
