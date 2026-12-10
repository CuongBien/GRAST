// Build the editable defense deck with the supplied Codex Artifact Tool runtime.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { createRequire } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
function option(name) {
  const i = args.indexOf(name);
  if (i < 0 || !args[i + 1]) throw new Error(`Required option: ${name}`);
  return path.resolve(args[i + 1]);
}
const modules = option('--runtime-modules');
const skill = option('--skill-dir');
const python = option('--python');
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
process.env.RUNTIME_NODE_MODULES = modules;
const runtimeRequire = createRequire(path.join(modules, '__grast__.cjs'));
const { Presentation, PresentationFile } = await import(pathToFileURL(runtimeRequire.resolve('@oai/artifact-tool')).href);
const { finalizePresentation, applyPresentationChartFont } = await import(
  pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const read = async p => JSON.parse(await fs.readFile(path.join(root, p), 'utf8'));
const source = await read('reports/defense/presentation.json');
for (const [p, expected] of Object.entries(source.sources_lf_sha256)) {
  const text = (await fs.readFile(path.join(root, p), 'utf8')).replace(/\r\n/g, '\n');
  if (createHash('sha256').update(text).digest('hex') !== expected) throw new Error(`Evidence changed: ${p}`);
}
if (source.slides.length !== 16 || source.slides.reduce((n, s) => n + s.seconds, 0) !== 600)
  throw new Error('Deck must contain 12 timed main slides and 4 backup slides');
const benchmark = await read('experiments/wp10_1_validation_20261129.json');
const online = await read('experiments/wp10_3_validation_20261130.json');
const cases = await read('experiments/wp10_4_error_cases_20261130.json');
const metrics = benchmark.overall_metrics;
const stage = path.join(root, 'artifacts/wp11-4/slides');
const final = path.join(root, 'output/presentations/grast_defense.pptx');
await fs.mkdir(stage, { recursive: true });
await fs.mkdir(path.dirname(final), { recursive: true });
const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const INK = '#15364A', MUTED = '#4D6573', RUST = '#A24B31', FONT = 'Arial';

function text(s, content, x, y, w, h, size = 22, color = INK, bold = false, font = FONT) {
  const shape = s.shapes.add({ geometry: 'textbox', position: { left:x, top:y, width:w, height:h },
    fill: 'none', line: { fill:'none', width:0 } });
  shape.text = content;
  shape.text.style = { fontFamily:font, fontSize:`${size}pt`, color, bold };
  return shape;
}
function groups(s, entries, {x=76, y=190, width=1100, gap=130, size=22} = {}) {
  const headingHeight=width<400?65:47;
  entries.forEach(([label, body], i) => {
    text(s, label, x, y+i*gap, width, headingHeight, size+1, INK, true);
    text(s, body, x, y+i*gap+headingHeight, width, gap-headingHeight-1, size, MUTED);
  });
}
function table(s, values, widths, top=190, height=360, size=19) {
  const t = s.tables.add({ rows:values.length, columns:values[0].length,
    left:76, top, width:1120, height, columnWidths:widths, values });
  t.borders.assign({ style:'solid', fill:'#C9D5DC', width:0.5 });
  for (let r=0; r<values.length; r++) {
    t.rows[r].height = height/values.length;
    for(let c=0; c<values[0].length; c++) {
      const cell=t.getCell(r,c);
      cell.fill = r===0 ? '#EAF0F3' : '#FFFFFF';
      cell.text.style = { fontFamily:FONT, fontSize:`${size}pt`, color:INK, bold:r===0 };
    }
  }
  return t;
}
function chart(s, type, config) {
  // Excel retains 15 significant digits; six decimals exceed the displayed precision.
  // Full source numbers remain unchanged in the versioned experimental receipts.
  config = {...config, series:config.series.map(series=>({...series,
    values:series.values.map(value=>Number(value.toFixed(6)))}))};
  const c=s.charts.add(type, { position:{left:76,top:190,width:790,height:390},
    chartFill:'#FFFFFF', plotAreaFill:'#FFFFFF',
    xAxis:{ textStyle:{typeface:FONT,fontSize:'17pt'} },
    yAxis:{ textStyle:{typeface:FONT,fontSize:'17pt'}, majorGridlines:{fill:'#DDE5E9',width:.5} },
    legend:{position:'bottom',overlay:false,textStyle:{typeface:FONT,fontSize:'17pt'}},
    ...config });
  applyPresentationChartFont(c, {fontFamily:FONT});
  return c;
}
const formulae=['112 − 30','27 + 65','109 − 53','16 − 55','105 − 13'];
for (const item of source.slides) {
  const s=p.slides.add(); s.background.fill='#FFFFFF';
  s.speakerNotes.text = `${item.backup?'Backup slide':`Planned ${item.seconds} seconds`}\n\n${item.notes}\n\nChart workbooks use six decimal places; full values remain in the original receipts.\n\nSources:\n${item.sources.join('\n')}`;
  if (item.kind==='cover') {
    text(s,item.title,76,90,1120,225,42,INK,true);
    text(s,'A study of reliability and compute efficiency\nin a 46.15M language model built from scratch',80,350,1090,110,24,MUTED);
    text(s,`${source.author}\n${source.department}\n${source.institution} · 1 December 2026`,80,550,1100,118,17,MUTED);
    continue;
  }
  text(s,item.title,72,45,1130,115,32,INK,true);
  let footer = `${item.backup?'Backup':`Slide ${item.number} of 12`} · GRAST`;
  if (item.kind==='text' || item.kind==='architecture') groups(s,item.body);
  if (item.kind==='cohorts') {
    table(s,[['Cohort','Size','Interpretation'],
      ['Recovery gate','48 questions','Development-only; 44 authored questions'],
      ['Confidence pilot','20 questions','Fit partition; 3 seeds; K16; diagnostic-only'],
      ['System profiling','40 requests','Synthetic L128/512/1024/2048; B1'],
      ['Policy profiling','4 questions','2 seeds × 3 repeats × 5 methods = 120 requests']],
      [310,240,570],185,390,19);
    text(s,'Repeated seeds and timing repeats are not new independent questions',80,595,1110,45,20,RUST);
    footer='Sources: WP09 protocol and WP10.3 receipts; the cohorts are never pooled';
  }
  if (item.kind==='agreement') {
    chart(s,'line',{categories:metrics.map(r=>String(r.k)),hasLegend:true,
      series:[{name:'Agreement',values:metrics.map(r=>r.mean_agreement),line:{fill:INK,width:3},marker:{symbol:'circle',size:7}},
              {name:'Winner accuracy',values:metrics.map(r=>r.majority_accuracy_at_k),line:{fill:RUST,width:3},marker:{symbol:'square',size:7}}],
      xAxis:{title:'Prefix K',textStyle:{typeface:FONT,fontSize:'17pt'}},
      yAxis:{min:0,max:1.1,majorUnit:.2,numberFormatCode:'0%',textStyle:{typeface:FONT,fontSize:'17pt'}}});
    groups(s,item.body,{x:915,y:185,width:290,gap:154,size:18});
    footer='20 unique calibration-fit questions · seeds 42/43/44 · selected-900 · T=0.8 · FP32';
  }
  if (item.kind==='prefix') {
    chart(s,'bar',{categories:metrics.map(r=>'K'+r.k),hasLegend:false,
      series:[{name:'Mean prefix tokens',values:metrics.map(r=>r.mean_consumed_prefix_tokens),fill:INK}],
      barOptions:{direction:'column'},
      dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.0',textStyle:{typeface:FONT,fontSize:'17pt'}},
      yAxis:{min:0,max:450,title:'Mean logical prefix tokens',textStyle:{typeface:FONT,fontSize:'17pt'}}});
    groups(s,item.body,{x:915,y:185,width:290,gap:154,size:18});
    footer='Paired prefixes of the same bank; 60 question-seed trials share 20 unique questions';
  }
  if (item.kind==='cases_two') {
    table(s,[['Question','Gold','Displayed trace','Vote share'],
      [formulae[0],cases[0].reference,cases[0].representative_text.split('</think>')[0],'100.00%'],
      [formulae[1],cases[1].reference,cases[1].representative_text.split('</think>')[0],'87.50%']],
      [240,130,530,220],210,280,22);
    text(s,'Valid final-answer markers do not establish correct arithmetic',80,535,1100,60,23,RUST,true);
    footer='Curated observations · seed 42 · K16 · gold visible to the evaluator only';
  }
  if (item.kind==='cache') {
    const lengths=[128,512,1024,2048];
    chart(s,'line',{categories:lengths.map(String),hasLegend:true,
      series:['cached','uncached'].map((mode,i)=>({name:i?'Uncached':'Cached',
        values:lengths.map(l=>online.system_summaries.find(r=>r.prompt_length===l&&r.mode===mode).summary.decode_tokens_per_second.p50),
        line:{fill:i?RUST:INK,width:3},marker:{symbol:i?'square':'circle',size:7}})),
      xAxis:{title:'Prompt length L',textStyle:{typeface:FONT,fontSize:'17pt'}},
      yAxis:{min:0,max:26,title:'Median decode tokens/s',textStyle:{typeface:FONT,fontSize:'17pt'}}});
    groups(s,item.body,{x:915,y:185,width:290,gap:154,size:18});
    footer='Five measured repeats per condition; L2048 context-capacity override is not a quality result';
  }
  if (item.kind==='savings') {
    const savings=online.consensus_vs_fixed_k16_same_subset;
    chart(s,'bar',{categories:['Logical prefix','Physical tokens','Request latency'],hasLegend:false,
      series:[{name:'Savings vs fixed-K16',values:[savings.saving_from_mean_prefix_tokens,
        savings.saving_from_mean_physical_tokens,savings.saving_from_mean_request_latency],fill:INK}],
      barOptions:{direction:'column'},
      dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.00%',textStyle:{typeface:FONT,fontSize:'17pt'}},
      yAxis:{min:0,max:.8,numberFormatCode:'0%',textStyle:{typeface:FONT,fontSize:'17pt'}}});
    groups(s,item.body,{x:915,y:185,width:290,gap:154,size:18});
    footer='Consensus vs fixed-K16 · RTX 4060 Laptop · FP32 · no accuracy-preserving efficacy established';
  }
  if (item.kind==='demo') {
    groups(s,item.body,{y:180,gap:115,size:21});
    text(s,'grast reproduce --kit dist/grast-wp11-3-demo-repro.zip',80,565,1120,58,19,INK,false,'Courier New');
    footer='The profiler clocks are historical; demo output is illustrative and can be wrong';
  }
  if (item.kind==='cases_all') {
    table(s,[['Question','Gold','Prediction','K16 vote share'],...cases.map((r,i)=>
      [formulae[i],r.reference,r.prediction,(100*r.vote_share).toFixed(2)+'%'])],
      [340,220,270,290],185,390,22);
    text(s,'All five representative outputs are format-valid and incorrect',80,595,1110,48,21,RUST);
    footer='WP10.4 fixed hash/stratum selection; five questions are not five causal failure types';
  }
  if (item.kind==='policies') {
    table(s,[['Policy','Observed signal','Boundary'],
      ['Fixed-K plurality','Canonical answer counts','Tie → earliest class; invalid abstains'],
      ['Unanimous-min2','Full prefix agreement','No correctness probability'],
      ['Raw threshold','Current-prefix agreement','Preset; not a learned real threshold'],
      ['CGES-style LNS','Raw response likelihood','17 fixed slots; uncalibrated pseudo-score']],
      [290,370,460],180,420,18);
    footer='All real variants are diagnostic; no synthetic calibrator is applied to the real model';
  }
  if (item.kind==='calibration') {
    table(s,[['Partition','Observed collection','Status'],
      ['Calibration fit','20 of 60 questions','All-wrong pilot; no model calibrator'],
      ['Threshold selection','0 of 40 scored','Reserved; no learned real threshold'],
      ['Confidence evaluation','0 of 100 scored','Unopened in this confidence study']],
      [340,320,460],190,330,19);
    text(s,'Earlier capability protocols used their own test splits',80,560,1110,50,22,RUST,true);
    footer='Four-feature logistic implementation is verified on authored synthetic fixtures only';
  }
  if (item.kind==='references') {
    groups(s,[['Foundational components','Vaswani et al. (2017) · Sennrich et al. (2016)\nSu et al. (2021) · Zhang & Sennrich (2019)\nShazeer (2020)'],
      ['Reasoning and confidence','Wei et al. (2022) · Wang et al. (ICLR 2023)\nGuo et al. (ICML 2017) · Aghazadeh et al. (2025, v1)'],
      ['Data and project evidence','Eldan & Li (2023) · Cobbe et al. (2021)\nVersioned WP04–WP11 receipts; full bibliography in the paper']],
      {y:180,gap:145,size:19});
    footer='Full source links are in speaker notes and reports/paper/references.bib';
  }
  text(s,footer,76,655,1130,42,12,MUTED);
}
const candidate=path.join(stage,'candidate.pptx');
await(await PresentationFile.exportPptx(p)).save(candidate);
for(let i=0;i<p.slides.items.length;i++) {
  const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
  await fs.writeFile(path.join(stage,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
await fs.mkdir(path.join(stage,'validated'),{recursive:true});
const revision=randomUUID();
const verified=path.join(stage,'validated',`validated-${revision}.pptx`);
const validationReceipt=path.join(stage,`validation-${revision}.json`);
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:verified,
  pythonExecutable:python,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  explicitTotalSlideCount:16, requiredNativeChartOwnerSlides:[6,7,9,10],
  requiredNativeTableOwnerSlides:[5,8,13,14,15], materializeLiteralChartWorkbooks:true,
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit',
    ...[5,8,13,14,15].flatMap(n=>['--require-native-table-slide',String(n)])],
  fontPolicy:{basis:'design',families:['Arial','Courier New']},verifyArtifactToolImport:true,
  receiptPath:validationReceipt});
await fs.copyFile(verified,final);
await fs.copyFile(validationReceipt,path.join(stage,'latest_validation.json'));
await fs.writeFile(path.join(stage,'build.json'),JSON.stringify({slides:16,main_slides:12,backup_slides:4,
  planned_seconds:600,final_pptx:final,finalizer:result},null,2));
console.log(JSON.stringify({slides:16,main_slides:12,backup_slides:4,planned_seconds:600,final_pptx:final}));
