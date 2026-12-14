const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict"),{Worker:NWorker}=require("worker_threads");
const store=new Map(),els={},dbs={meta:new Map(),weights:new Map()};
class El{
 constructor(n){this.style={};this.name=n;this.value='';this.children=[]}
 set innerHTML(h){this.html=h;for(let m of h.matchAll(/on(?:click|keydown|change|input)="(.*?)"/gs)){
 let code=m[1].replaceAll('&quot;','"').replaceAll('&#39;',"'").replaceAll("&amp;","&");
 new Function(code);
 }}
 get innerHTML(){return this.html}
 click(){}focus(){}showModal(){console.log("modal",this.html.slice(0,260))}close(){}append(){}scrollIntoView(){}
}
const workers=[]
class Worker{
 constructor(blob){this.promise=blob.text().then(s=>{let w=new NWorker('const { parentPort }=require("worker_threads");const postMessage=x=>parentPort.postMessage(x);'+s+';parentPort.on("message",data=>onmessage({data}))',{eval:true});workers.push(w);w.on('message',data=>this.onmessage({data}));w.on('error',console.error);return w})}
 async postMessage(x){(await this.promise).postMessage(x)}
 async terminate(){return (await this.promise).terminate()}
}
let ctx=vm.createContext({document:{querySelector:()=>({content:"STUDIO_LOCAL_KEY"}),getElementById:k=>els[k]??=new El(k),createElement:k=>new El(k)},window:{scrollTo(){}},localStorage:{getItem:k=>store.get(k),setItem:(k,v)=>store.set(k,v)},URL:{createObjectURL:x=>x,revokeObjectURL(){}},setTimeout,clearTimeout,Worker,Blob,Buffer,console,fs,assert,dbs,confirm:()=>true,TextDecoder,TextEncoder});
vm.runInContext(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0],ctx);
vm.runInContext(String.raw`
(async()=>{
 await pause(5);
 db=async(store,method,data,key)=>{let m=dbs[store];if(method==='put')m.set(key,data);if(method==='get')return m.get(data);if(method==='getAll')return Array.from(m.values());if(method==='delete')m.delete(data)};
 let exports={};download=(n,content)=>{exports[n]=content;if(n.endsWith('.ipynb'))assert.ok(JSON.parse(content).cells.length>5)};
 console.log('nav',Object.keys(titles),D().train.length,D().valid.length,D().tests.length);
 for(let p of ['samples','chat','eval','docs','versions','fit']){go(p);assert.ok($('app').html.length>150)}
 for(let i=0;i<4;i++){
   switchSet(i);verify(D());mode('qwen');notebook();exportSet();mode('micro');
   await trainNow();let m=0;while(working&&m++<1500)await pause(15);assert.ok(current());console.log(D().name,current().history[0],current().history.at(-1),current().trainable);
   assert.ok(current().history.at(-1).train<current().history[0].train);
   go('chat');fillQ(-1);await ask();console.log('generation',chat[0].pair);assert.ok(chat[0].pair[1]);
   $('ask').value='给个新人建议';await ask();assert.equal(chat.length,2);
   go('eval');await startEval();assert.equal(drill.answers.length,D().tests.length);D().tests.forEach((e,i)=>rate(i%4));assert.equal(data.reports[reportKey()].items.length,D().tests.length);
   exportReport();go('versions');await weightFile(0);let orig=copy(chat[0].pair);let raw=exports[current().id+'.lianmo'];
   if(i===0){
 let bytes=Buffer.from(await raw.arrayBuffer()),n=bytes.indexOf(10);
 let meta=JSON.parse(bytes.subarray(0,n));delete meta.report;
 raw=new Blob([JSON.stringify(meta)+String.fromCharCode(10),bytes.subarray(n+1)]);

 }
 assert.ok(raw.size>10000);loadWeights();$('inputFile').files=[raw];await $('inputFile').onchange();
   let decoded=await getPairs(current(),[{q:D().train[0].q,prev:[],ctx:''}]);assert.deepEqual(decoded[0],orig);go('fit')
 }
 switchSet(0);go('docs');$('query').value='回声小组下一次复盘安排在什么时候？';findDocs();assert.ok($('found').html.includes('周四'));
 $('source').value='回声计划 · 排期';$('text').value='回声小组把下一次复盘安排在周六下午三点。';kbi=1;storeDoc();findDocs();assert.ok($('found').html.includes('周六'));
 go('samples');$('q').value=D().train[0].q;$('ctx').value='';$('a').value='这次改写以后，预期能记住这个答案。';storeRow();
 assert.ok(D().train[0].a.includes('记住'));let z=copy(D());z.valid[0].q=z.train[0].q;assert.throws(()=>verify(z));
 let check=engine.fit({...D(),config:{epochs:5,lr:.32,batch:1}});console.log('updated response',engine.generate(check.m,D().train[0],true));
 console.log('PASS web worker, 4 projects, blind test, docs, export, reimport');clearTimeout(toastId)
})()
`,ctx).catch(e=>{console.error(e);process.exitCode=1;for(let w of workers)w.terminate()});

// Exercise the page's loopback contract using a stub transport only. No model is loaded.
async function verifyConnectedUI(){
 const ui={}, requests=[];
 const example=JSON.parse(fs.readFileSync('examples/mentor.json','utf8'));
 const props={device:'cuda',kind:'qwen',purpose:'smoke',id:'test-smoke',created:12345,
  snapshot:example,name:example.name,bestEpoch:1,trainable:8,
  config:{model:'Qwen/Qwen2.5-0.5B-Instruct',epochs:1,lr:0.0002,batch:1,rank:8},
  history:[{epoch:0,train:3,valid:3},{epoch:1,train:2,valid:2}]};
 const linked=vm.createContext({
  document:{querySelector:()=>({content:'unit-token'}),getElementById:k=>ui[k]??=new El(k),createElement:k=>new El(k)},
  localStorage:{getItem(){return null},setItem(){}},window:{scrollTo(){}},setTimeout,clearTimeout,
  structuredClone,console,assert,
  fetch:async (route,opts)=>{
   assert.equal(opts.headers['X-Lianmo'],'unit-token');
   const body=JSON.parse(opts.body);
   requests.push({route,body});
   const obj={
    '/api/info':{versions:[props],preferred:'cuda',missing:[],status:{}},
    '/api/train':{task:'unit'},
    '/api/status':{task:'unit',busy:false,result:props.id,answers:[['a','b']]},
    '/api/compare':{task:'unit'}
   }[route];
   assert.ok(obj);
   return {ok:true,json:async()=>obj};
  }
 });
 vm.runInContext(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0],linked);
 await vm.runInContext(String.raw`(async()=>{
  await pause(10);
  assert.equal(data.mode,'qwen');
  assert.equal(cfg().device,'cuda');
  assert.ok($('app').html.includes('最小训练已保存'));
  assert.ok($('app').html.includes('CUDA'));
  await trainNow();
  assert.equal((await getPairs(current(),[{q:'测试问题'}]))[0][1],'b');
  clearTimeout(toastId)
 })()`,linked);
 const train=requests.find(x=>x.route==='/api/train').body;
 assert.equal(train.train.length,22);
 assert.equal(train.config.device,'cuda');
 assert.equal(train.config.epochs,2);
 assert.equal(requests.find(x=>x.route==='/api/compare').body.device,'cuda');
 console.log('PASS local UI contract with stub transport');
}
verifyConnectedUI().catch(e=>{console.error(e);process.exitCode=1});
