/* Copyright © 2026 The Causal-FLIP authors. All rights reserved.
   A browser illustration with synthetic patterns, independent of learned models. */
"use strict";

const patterns = ["A", "B", "C", "D"];
const descriptions = {
  manipulation: "Replace the input pattern with a different reference while keeping the scene fixed.",
  injection: "Introduce a target pattern into a scene with no added source trace.",
  anonymization: "Move toward the average of all four patterns. A balanced mix can still carry the input trace."
};

function blend(mode, source, target, fraction) {
  const input = patterns.map(p => Number(mode !== "injection" && source === p));
  const endpoint = patterns.map(p => mode === "anonymization" ? 1 / patterns.length : Number(target === p));
  return {input, edited: input.map((x,i) => x + fraction * (endpoint[i]-x))};
}

function wave(x, y) {
  const u = 2 * Math.PI * x, v = 2 * Math.PI * y;
  return [Math.cos(24*u+18*v), Math.cos(24*u-18*v), Math.cos(32*u), Math.cos(24*v)];
}

function readout(values) {
  const peak = Math.max(...values);
  if (peak < 1e-8) return "No trace";
  const top = patterns.filter((_,i) => Math.abs(peak-values[i]) < 1e-8);
  if (top.length === patterns.length) return "Balanced";
  return top.length === 1 ? "Pattern " + top[0] : top.join(" / ") + " tie";
}

// Render an original landscape. This base is cached while the trace is edited.
function landscape(width, height, scene) {
  const paint = document.createElement("canvas");
  paint.width = width;
  paint.height = height;
  const ctx = paint.getContext("2d");
  const themes = [
    ["#96c9eb","#ffdcad","#fff5c5","#adabbe","#758fb2","#45648d","#1f3b62","#0e2240"],
    ["#172048","#b292ba","#fff1cf","#797aad","#525681","#3f4268","#292947","#12172f"],
    ["#83bdbf","#fff4cc","#ffcb76","#9fb6a9","#6e9b94","#427473","#234d56","#10313b"]
  ];
  const colors = themes[scene];
  let state = 9 + scene;
  function rnd() {
    state=(Math.imul(state,1664525)+1013904223)>>>0;
    return state / 4294967296;
  }
  function sky(top, bottom, a, b) {
    const grad=ctx.createLinearGradient(0,top,0,bottom);
    grad.addColorStop(0,a); grad.addColorStop(1,b);
    ctx.fillStyle=grad;
    ctx.fillRect(0,top,width,bottom-top);
  }
  const lake=height*.72;
  sky(0,lake+1,colors[0],colors[1]);
  if(scene===1) {
    for(let i=0;i<100;i++) {
      ctx.fillStyle="rgba(255,255,242,"+rnd()+")";
      ctx.fillRect(rnd()*width,rnd()*height*.5,1.7,1.7);
    }
  }
  ctx.fillStyle=colors[2];
  ctx.beginPath();
  const sun=width*[.68,.32,.53][scene];
  ctx.arc(sun,height*[.31,.21,.39][scene],width*.085,0,Math.PI*2);
  ctx.fill();
  function ridge(index, center, amplitude, baseline, color, closeAt) {
    ctx.fillStyle=color;
    ctx.beginPath(); ctx.moveTo(0,closeAt);
    let jitter=0;
    for(let x=0;x<=width;x++) {
      const t=x/width, distance=Math.abs(t-center);
      const shape = Math.max(0,1-distance*1.78);
      jitter=jitter*.93+(rnd()-.5)*2.4;
      const edge=Math.sin(15*t+index)*.023+Math.sin(49*t-index)*.009+Math.cos(134*t)*.002;
      const y=height*(baseline-amplitude*shape+edge)+jitter;
      ctx.lineTo(x,y);
    }
    ctx.lineTo(width,closeAt); ctx.closePath(); ctx.fill();
  }
  const centers=[[.28,.82,.05,.98],[.76,.1,.93,-.09],[.13,.92,.28,1.12]][scene];
  centers.forEach((c,i)=>ridge(i+scene,c,[.32,.23,.24,.19][i],.60+i*.057,colors[i+3],lake+1));
  sky(lake,height,scene===1?"#9e91b0":"#e4decf",colors[5]);
  for(let j=0;j<280;j++) {
    const t=rnd(), light=j<90;
    ctx.fillStyle=light ? "#ffefbf" : colors[5];
    ctx.globalAlpha=(1-t)*.62;
    const len=width*rnd()*.085;
    ctx.fillRect(light?sun+(rnd()-.5)*t*120-len/2:width*rnd(),lake+t*(height-lake),len,1.3);
  }
  ctx.globalAlpha=1;
  ridge(4,scene===1?.95:.04,.25,1.018,colors[7],height);
  return ctx.getImageData(0,0,width,height);
}

function start() {
  const $ = id => document.getElementById(id);
  const src=$("source"), dst=$("target"), slider=$("mix");
  const before=$("before"), after=$("after");
  const {width:w,height:h} = before;
  const fields = Array.from({length:4},()=>new Float32Array(w*h));
  for(let i=0;i<w*h;i++) {
    const value=wave(i%w/w,Math.floor(i/w)/h);
    for(let j=0;j<4;j++) fields[j][i]=value[j];
  }
  let scene=0,base=landscape(w,h,scene),source="A",target="B";
  const current=group=>document.querySelector('input[name="'+group+'"]:checked').value;
  function render(canvas, weights, trace) {
    const ctx=canvas.getContext("2d"), pixels=ctx.createImageData(w,h);
    for(let k=0;k<w*h;k++){
      const i=4*k;
      const amplitude=fields[0][k]*weights[0]+fields[1][k]*weights[1]+fields[2][k]*weights[2]+fields[3][k]*weights[3];
      if(trace){
        pixels.data[i]=128+amplitude*114;
        pixels.data[i+1]=146+amplitude*99;
        pixels.data[i+2]=183+amplitude*67;
      } else {
        for(let c=0;c<3;c++) pixels.data[i+c]=base.data[i+c]+amplitude*15;
      }
      pixels.data[i+3]=255;
    }
    ctx.putImageData(pixels,0,0);
    const label=readout(weights);
    $(canvas.id+"-tag").textContent=label;
    canvas.setAttribute("aria-label",(canvas===before?"Input":"Edited")+(trace?" trace layer, ":" landscape, ")+label);
  }
  function draw(){
    const mode=current("mode"), trace=current("layer")==="trace", fraction=Number(slider.value)/100;
    const {input,edited}=blend(mode,source,target,fraction);
    $("amount").value=slider.value+"%";
    render(before,input,trace); render(after,edited,trace);
    document.querySelectorAll("#meters div").forEach((el,i)=>{
      el.querySelector("meter").value=edited[i];
      el.querySelector("output").value=Number(edited[i].toFixed(4)).toString();
    });
  }
  function options(control, entries, chosen){
    control.replaceChildren(...entries.map(x=>new Option(patterns.includes(x)?"Pattern "+x:x,x)));
    control.disabled=entries.length===1;
    control.value=chosen;
  }
  function sync(){
    const mode=current("mode");
    $("mode-description").textContent=descriptions[mode];
    const targets=patterns.filter(p=>mode!=="manipulation" || p!==source);
    if(!targets.includes(target)) target=targets[0];
    if(mode==="injection") options(src,["No pattern"],"No pattern");
    else options(src,patterns,source);
    if(mode==="anonymization") options(dst,["Balanced"],"Balanced");
    else options(dst,targets,target);
    draw();
  }
  src.addEventListener("change",()=>{source=src.value;sync()});
  dst.addEventListener("change",()=>{target=dst.value;draw()});
  slider.addEventListener("input",draw);
  document.querySelectorAll("fieldset input").forEach(x=>x.addEventListener("change",sync));
  $("scene").addEventListener("click",()=>{
    scene=(scene+1)%3;base=landscape(w,h,scene);draw();
  });
  $("reset").addEventListener("click",()=>{
    source="A";target="B";scene=0;base=landscape(w,h,0);slider.value=100;
    document.querySelector('input[value="manipulation"]').checked=true;
    document.querySelector('input[value="scene"]').checked=true;
    sync();
  });
  sync();

  let clear;
  const flash=message=>{
    clearTimeout(clear);
    document.querySelector(".toast").textContent=message;
    clear=setTimeout(()=>document.querySelector(".toast").textContent="",3000);
  };
  async function copyCitation(){
    const bib=$("bib");
    try{
      await navigator.clipboard.writeText(bib.textContent);
      flash("BibTeX copied");
    }catch{
      const range=document.createRange();
      range.selectNodeContents(bib);
      const selection=window.getSelection();
      selection.removeAllRanges();selection.addRange(range);
      let copied=false;
      try{copied=document.execCommand("copy")}catch{}
      if(copied){selection.removeAllRanges();flash("BibTeX copied")}
      else{bib.scrollIntoView({block:"center"});flash("Citation selected. Press Ctrl+C or ⌘C to copy.")}
    }
  }
  document.querySelectorAll("[data-copy]").forEach(el=>el.addEventListener("click",copyCitation));
  const viewer=$("figure-viewer");
  document.querySelectorAll('[aria-controls="figure-viewer"]').forEach(trigger=>{
    trigger.addEventListener("click",()=>viewer.showModal());
  });
  viewer.addEventListener("click",event=>{
    if(event.target===viewer) viewer.close();
  });
  const account=location.hostname.match(/^([a-z0-9-]+)\.github\.io$/i);
  const repo=location.pathname.split("/")[1];
  if(account && repo && /^[a-z0-9._-]+$/i.test(repo) && repo!=="index.html"){
    $("repository").href="https://github.com/"+account[1]+"/"+repo;
    $("repository").hidden=false;
  }
}

if (typeof document !== "undefined") start();
if (typeof module !== "undefined") module.exports={blend,readout,wave};
