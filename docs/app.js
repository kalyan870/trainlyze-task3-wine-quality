const form=document.querySelector("#form"), fields=document.querySelector("#fields");
let spec, example;
function render(){
 fields.replaceChildren();
 const names=[...spec.numeric,...spec.categorical];
 names.forEach(name=>{
  const label=document.createElement("label");
  label.textContent=name.replaceAll("_"," ").replace(/([a-z])([A-Z])/g,"$1 $2");
  const idx=spec.categorical.indexOf(name);
  const el=document.createElement(idx>=0?"select":"input");
  el.name=name;
  if(idx>=0){spec.categories[idx].forEach(v=>{const o=document.createElement("option");o.value=v;o.textContent=v;el.append(o);});el.value=example[name]??spec.modes[idx];}
  else{el.type="number";el.step="any";el.value=example[name]??"";}
  label.append(el);fields.append(label);
 });
}
function predict(){
 const fd=new FormData(form), v=[];
 spec.numeric.forEach((n,i)=>{const raw=fd.get(n);const x=raw===""?spec.medians?.[i]??0:Number(raw);if(!Number.isFinite(x))throw Error("Invalid value");v.push(x);});
 spec.categorical.forEach((n,i)=>spec.categories[i].forEach(c=>v.push((fd.get(n)||spec.modes[i])===c?1:0)));
 let sum=0;
 for(const [left,right,feature,threshold,prob] of spec.trees){
  let i=0;while(left[i]!==-1){i=Math.fround(v[feature[i]])<=threshold[i]?left[i]:right[i];}sum+=prob[i];
 }
 const p=sum/spec.trees.length;
 document.querySelector("#label").textContent=spec.kind==="churn"?(p>=.5?"Predicted churn":"Predicted retention"):(p>=.5?"Premium grade":"Standard grade");
 document.querySelector("#score").textContent=(p*100).toFixed(1)+"% estimated "+(spec.kind==="churn"?"churn":"premium")+" probability";
 document.querySelector("#fill").style.width=(p*100)+"%";
}
Promise.all([fetch("model.json").then(r=>r.json()),fetch("example.json").then(r=>r.json())]).then(([m,e])=>{spec=m;example=e;render();}).catch(()=>{document.querySelector("#label").textContent="Unable to load model";});
form.addEventListener("submit",e=>{e.preventDefault();if(spec)predict();});
document.querySelector("#reset").addEventListener("click",()=>{if(spec)render();});
