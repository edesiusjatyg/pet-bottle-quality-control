import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const runtime=process.env.CODEX_PRIMARY_RUNTIME_NODE_MODULES;
const api=runtime?pathToFileURL(path.join(runtime,'@oai/artifact-tool/dist/artifact_tool.mjs')).href:'@oai/artifact-tool';
const {FileBlob,PresentationFile}=await import(api);
const source=path.join(ROOT,'docs/templates/Final_Presentation_Base.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const snapshot=await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.text','elements.position']});
const rows=JSON.parse(await fs.readFile(path.join(ROOT,'docs/final_verification/final_metrics.json'),'utf8'));
const benchmark=JSON.parse(await fs.readFile(path.join(ROOT,'docs/final_verification/benchmark/benchmark.json'),'utf8'));
const fmt=x=>Number(x).toFixed(3).replace('.',',');
const delta=(model,split)=>{const raw=rows.find(r=>r.model===model&&r.split===split&&r.experiment==='Raw+DL');const roi=rows.find(r=>r.model===model&&r.split===split&&r.experiment==='PCD+DL');return '+'+fmt(roi.macro_f1-raw.macro_f1);};
const record=i=>snapshot.records[i-1];
function text(i,old,next,size=18,color='#1a1a1a'){
 const matches=record(i).elements.filter(e=>e.kind==='textbox'&&e.text===old);
 if(matches.length!==1)throw Error('Missing unique text on slide '+i+': '+old);
 const shape=p.resolve(matches[0].id);
 shape.text=next.split('\n').map(line=>({runs:[{run:line,style:{typeface:'Calibri',fontSize:size+'pt',color}}],paragraphStyle:{spaceAfter:600}}));
 return shape;
}
function body(i,next,size=18){const el=record(i).elements.filter(e=>e.kind==='textbox').at(-1);return text(i,el.text,next,size);}
function table(i){return p.resolve(record(i).elements.find(e=>e.kind==='table').id);}
for(const i of [8,9]){
 const t=table(i);const metrics=rows.filter(r=>r.split===(i===8?'val':'test'));
 for(const [r,m] of metrics.entries())for(const [c,k] of ['accuracy','precision','recall','macro_f1'].entries())t.cells.set(r+1,c+2,fmt(m[k]));
}
text(1,record(1).elements.filter(e=>e.kind==='textbox').at(-1).text,'Kelompok 15, Teknik Informatika, FILKOM Universitas Brawijaya\nEdesius Jaty Giovanni (Ivan), 245150200111021\nedesiusjatyg@student.ub.ac.id\nAlia Atikah Sana (Alia), 245150207111053\naliaatikah12@student.ub.ac.id',14,'#ffffff').position={left:86.4,top:495,width:1104,height:180};
text(1,record(1).elements.find(e=>e.kind==='textbox').text,'Inspeksi Visual Botol PET\nAquviva 700 ml',44,'#ffffff');
body(3,'Split acak per foto, berstratifikasi, 40:30:30, seed 2026.\nTanpa ID botol, independensi antarsplit belum terjamin.\niPhone, jarak sekitar 40–70 cm, frontal/miring sekitar 45°.\nAkuisisi di UB sekitar empat minggu. Total lengkap: 156 foto.',15);
text(9,record(9).elements.filter(e=>e.kind==='textbox')[1].text,'Konfigurasi dikunci sebelum evaluasi, hasil bersifat eksploratif',16,'#5a5a5a');
body(9,'DINOv2 PCD: 41/47 benar, macro-F1 0,873. Raw: 38/47 benar, F1 0,817.\nKonfigurasi dan checkpoint tetap, tanpa refit atau seleksi ulang dari test.\nFoto test telah dipakai dalam pengembangan, sehingga hasil bukan evaluasi independen.',18);
table(10).cells.set(2,4,delta('DINOv2','test'));
table(10).cells.set(1,3,delta('MobileNetV3','val'));
table(10).cells.set(2,3,delta('DINOv2','val'));
body(10,'ROI meningkatkan F1 pada kedua backbone dalam validation dan test v4.\nDugaan: framing botol yang lebih konsisten membantu pengenalan bentuk dan label. Faktor pose, framing, dan latar belum diisolasi.\nPada 54 foto sebelumnya, arah efek ROI berbeda. Konfirmasi perlu botol fisik baru.',18);
body(12,'Validation DINOv2 PCD: 2 error.\nTest PCD: 6 error, termasuk 4 normal dan 2 label miring.\nKotak normal01 jatuh di dasar botol. ROI utuh juga dapat salah.',16);
body(13,'Enam model berjalan lokal.\nMedian '+fmt(benchmark.median_seconds)+' detik/foto di CPU setelah warm-up, tanpa transfer jaringan.\nHTTP, CLI, dan hasil tersimpan cocok pada 282 prediksi validation.\nPresentasi memakai frontend dan backend localhost.',16);
const contribution=table(14);
contribution.deleteRows({index:3,count:1});
for(let r=1;r<3;r++){contribution.cells.set(r,0,['Ivan','Alia'][r-1]);contribution.cells.set(r,1,['Dataset bersama Alia. Deep learning, MobileNetV3 dan DINOv2.','Dataset bersama Ivan. Machine learning, SVM dan XGBoost.'][r-1]);}
body(15,'DINOv2 PCD: F1 validation 0,959 dan test eksploratif 0,873.\nROI meningkatkan F1 DINOv2 dari 0,817 ke 0,873 pada test. MobileNetV3 naik dari 0,751 ke 0,805.\nCLAHE menaikkan IoU kotak, tetapi tidak konsisten memperbaiki klasifikasi.\nKeterbatasan: 156 foto, tanpa ID botol dan test yang telah diamati. Evaluasi akhir memerlukan botol fisik baru.',19);
const pictures={3:['samples.png'],4:['pipeline.png'],5:['pcd_steps.png'],8:['val_f1.png'],12:['cm_mobilenet_pcd_val.png','cm_dino_pcd_val.png'],13:['demo_screenshot.png']};
for(const [number,names] of Object.entries(pictures)){
 const images=record(Number(number)).elements.filter(e=>e.kind==='image');
 for(const [index,name] of names.entries()){
  const image=p.resolve(images[index].id);const frame=image.frame;
  const bytes=await fs.readFile(path.join(ROOT,'docs/laporan_final/figures',name));image.replace({blob:new Uint8Array(bytes),contentType:'image/png',fit:'contain',alt:name});image.frame=frame;
 }
}
for(const s of snapshot.records){
 if(s.index>0){const heads=s.elements.filter(e=>e.kind==='textbox');const title=p.resolve(heads[0].id);title.name='Title';title.position={...heads[0].position,height:60};if(heads[1]&&heads[1].position.top<160)p.resolve(heads[1].id).name='Subtitle';}
 p.resolve(s.id).speakerNotes.text=[{runs:[{run:'Notes',style:{bold:true}}]},{runs:[{run:s.index===0?'Presentasikan perbandingan PCD+ML, Raw+DL, dan PCD+DL. Kelompok beranggotakan Edesius Jaty Giovanni (Ivan) dan Alia Atikah Sana (Alia), Teknik Informatika. Seluruh dataset lengkap berjumlah 156 foto.':'Bedakan validation dari test eksploratif. Jangan menyimpulkan generalisasi pada botol baru dari split per foto ini.'}]},{runs:[]},{runs:[]},{runs:[{run:'Sources',style:{bold:true}}]},{runs:[{run:'docs/final_verification/final_metrics.csv, progress3_403030/results_v4_dino_v2s/final_test/receipt.json, docs/laporan_final/main.tex'}]},{runs:[{run:'https://github.com/edesiusjatyg/pet-bottle-quality-control/tree/deliverables/final-report'}]}];
}
const dest=path.join(ROOT,'build/presentation');await fs.mkdir(dest,{recursive:true});
await (await PresentationFile.exportPptx(p)).save(path.join(dest,'candidate.pptx'));
for(let i=0;i<p.slides.items.length;i++){
 const slide=p.slides.items[i];const stem=path.join(dest,'slide-'+String(i+1).padStart(2,'0'));
 const blob=await p.export({slide,format:'png',scale:1});await fs.writeFile(stem+'.png',new Uint8Array(await blob.arrayBuffer()));
 const layout=await slide.export({format:'layout'});await fs.writeFile(stem+'.json',await layout.text());
}
console.log('Updated and rendered',p.slides.items.length,'slides');
