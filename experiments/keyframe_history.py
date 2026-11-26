"""Paired 3.7 navigation runs on fixed public inputs; labels read only by report()."""
import argparse
import base64
import io
from collections import Counter
from multiprocessing import Process
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASETS = ('AVDN', 'CityNav', 'SatNav')
ARCHIVES = {
    'AVDN': 'out/unified_history37_repeat_20261117/shard_*/unified_history',
    'CityNav': 'out/23_citynav500_decision35/20261103/citynav',
    'SatNav': 'out/satnav_history_full_20261115/shard_*/direct_map'}
FROZEN = {'AVDN':'unified37_runtime', 'SatNav':'satnav_history_runtime'}
DECISION, REVIEW = 'qwen3.7-plus', 'qwen3.7-flash'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def shared_error_index(directory):
    divergence = directory/'requests/prefix_divergence.json'
    if not divergence.is_file():
        return None
    index = read(divergence)['request_index']
    path = directory/'requests'/f'{index:03d}.json'
    if path.is_file() and 'keyframe_history' not in read(path)['context']:
        return index
    return None


def prepare(out, seed, start, count, datasets, base, baseline_from=None, paired_from=(),
            min_catalog=0, catalog_tables=False, cross_base_prefix=False, repair_shared_errors=False):
    episodes = {}
    original = read(baseline_from/'protocol.json') if baseline_from else {}
    if repair_shared_errors and not original:
        raise ValueError('Shared-error repair needs its original paired experiment')
    for ds in datasets:
        records = [(e['episode_id'],str(p)) for p in sorted(ROOT.glob(ARCHIVES[ds]))
                   for e in rows(p/'episodes.jsonl')]
        if ds=='CityNav':
            # The published merge is a provenance index. Only IDs and public-input
            # locations are consumed here, never outcome or evaluator fields.
            sources = read(ROOT/'out/23_citynav500_decision35/20261103/merged_final_localization_evaluation.json')
            records = [(r['episode_id'],str(Path(r['result_path']).parents[2])) for r in sources['episodes']]
        ordered = sorted(records, key=lambda v: hashlib.sha256((seed+v[0]).encode()).digest())
        if len({i for i, p in records}) != {'AVDN':432,'CityNav':500,'SatNav':100}[ds]:
            raise ValueError('Incomplete public inputs for '+ds)
        if min_catalog:
            if ds!='CityNav':
                raise ValueError('The landmark catalog belongs to CityNav')
            sizes = {(str(folder), e['episode_id']):len(e['agent_input']['named_landmarks'])
                     for folder in {Path(p) for _,p in records} for e in rows(folder/'episodes.jsonl')}
            ordered = [(i,p) for i,p in ordered if sizes[p,i]>=min_catalog]
        if repair_shared_errors:
            selected = []
            for ident, folder in ordered:
                root = Path(original.get('paired_from',{}).get(ds+'/'+ident,baseline_from))/ds
                index = shared_error_index(root/'keyframe'/ident)
                if index is not None:
                    base_log = read(root/'baseline'/ident/'requests'/f'{index:03d}.json')
                    arm_log = read(root/'keyframe'/ident/'requests'/f'{index:03d}.json')
                    keys = ('context','system_prompt','model','temperature','thinking_budget','enable_thinking')
                    if (base_log['status'] != 'api_error' or any(base_log[k]!=arm_log[k] for k in keys)
                            or [a['sha256'] for a in base_log['assets']] != [a['sha256'] for a in arm_log['assets']]):
                        raise ValueError('Investigate a non-transport divergence before pairing: '+ident)
                    selected.append((ident,folder))
            ordered = selected
        episodes[ds] = ordered[start:start+count]
        if not episodes[ds]:
            raise ValueError('Empty sample for '+ds)
    relevant = [Path(__file__)]
    for pkg in ('navcore','CityNav','AVDN','SatNav'):
        relevant.extend((ROOT/pkg).rglob('*.py'))
    for name in FROZEN.values():
        relevant.extend((ROOT/'tests'/name).rglob('*.py'))
    state = {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in relevant}
    config = dict(seed=seed, start=start, count=count, base=base, episodes=episodes, decision=DECISION,
                  review=REVIEW, wire_encoding='JPEG quality 90, 4:4:4; both arms', runtime=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest())
    if catalog_tables:
        config['catalog_tables'] = True
    if min_catalog:
        config['min_catalog'] = min_catalog
    if repair_shared_errors:
        config['repair_shared_errors'] = True
    if baseline_from:
        old = read(baseline_from/'protocol.json')
        fields = ('decision','review','wire_encoding') if cross_base_prefix else ('decision','review','base','wire_encoding')
        for field in fields:
            if config[field] != old[field]:
                raise ValueError('Incompatible baseline protocol: ' + field)
        config['baseline_from'] = str(baseline_from.resolve())
        if cross_base_prefix:
            config['cross_base_prefix'] = True
    if paired_from:
        references = {}
        for reference in paired_from:
            prior = read(reference/'protocol.json')
            if any(prior[k] != config[k] for k in ('base','decision','review','wire_encoding','seed')):
                raise ValueError('Incompatible paired sample: '+str(reference))
            if bool(prior.get('catalog_tables')) != catalog_tables:
                raise ValueError('Different model-facing catalog encoding')
            for rel, sha in state.items():
                if rel.startswith('experiments/'):
                    continue
                prior_file = reference/'source'/rel
                if not prior_file.is_file():
                    raise ValueError('Missing paired source: '+rel)
                if hashlib.sha256(prior_file.read_bytes()).hexdigest() != sha:
                    # A trailing newline or checkout line-ending convention does not affect execution.
                    get_text = lambda path: path.read_text(encoding='utf-8-sig').rstrip('\n')
                    if get_text(prior_file) != get_text(ROOT/rel):
                        raise ValueError('Paired source mismatch: '+rel)
            for ds in datasets:
                target_members = dict(episodes[ds])
                for ident, folder in prior['episodes'].get(ds, []):
                    if target_members.get(ident) == folder:
                        key = ds+'/'+ident
                        if key in references:
                            raise ValueError('Overlapping paired references: '+key)
                        references[key] = str(reference.resolve())
        config['paired_from'] = references
    # JSON round-trip normalizes tuples before comparing a resumed run.
    config = json.loads(json.dumps(config))
    if (out/'protocol.json').exists() and read(out/'protocol.json') != config:
        raise ValueError('Experiment identity changed; use a fresh destination.')
    if not (out/'protocol.json').exists():
        for path in relevant:
            dest = out/'source'/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    save(out/'protocol.json',config)
    return config


def sat_options(entry, p):
    from SatNav.search_prior import search_region
    ident = entry['episode_id']
    init = next(r for r in rows(p/'initialization_results.jsonl') if r['episode_id']==ident)
    plan = next(r for r in rows(p/'semantic_plans.jsonl') if r['episode_id']==ident)
    diagnostics = init.get('diagnostics',{}) if init['status']=='ok' else {}
    route = dict(stop_condition=diagnostics.get('stop_condition',''), stages=[
        dict(heading_deg=s['heading_deg'], distance_m=s['distance_m']) for s in diagnostics.get('stages',[])])
    prior = search_region(entry['agent_input']['initial_pose']['heading_deg'],plan['plan'],
                          read(p/'frozen_training_text_prior.json')) if plan['status']=='ok' else None
    return dict(route_diagnostics=route, route_stop_gate=True, search_prior=prior, history_mode='direct_map')


def compact_transport(transport):
    """Same JPEG wire encoding in both arms; request journals retain the raw input assets."""
    from PIL import Image
    def call(url, model, key, messages, **settings):
        packed = []
        for message in messages:
            if not isinstance(message['content'],list):
                packed.append(message)
                continue
            parts = []
            for part in message['content']:
                if part['type'] != 'image_url':
                    parts.append(part)
                    continue
                raw = base64.b64decode(part['image_url']['url'].split(',',1)[1])
                with Image.open(io.BytesIO(raw)) as source:
                    output = io.BytesIO()
                    source.convert('RGB').save(output,format='JPEG',quality=90,subsampling=0)
                data = base64.b64encode(output.getvalue()).decode('ascii')
                parts.append(dict(type='image_url',image_url=dict(url='data:image/jpeg;base64,'+data)))
            packed.append(dict(message,content=parts))
        return transport(url,model,key,packed,**settings)
    return call


def transport_failed(directory):
    result = directory/'result.json'
    if not result.exists() or read(result)['termination'] != 'interface_error':
        return False
    return any(read(f)['status'] == 'api_error' for f in (directory/'requests').glob('[0-9]*.json'))


def pack_catalog(context):
    """Losslessly encode repeated public landmark fields for the large-catalog sensitivity run."""
    names = {}
    ref_keys = ['landmark_id','distance_to_center_m','distance_to_extent_m']

    def table(records):
        if not records:
            return []
        keys = list(records[0])
        if not all(set(r)==set(keys) for r in records):
            return records
        return dict(columns=keys,rows=[[r[k] for k in keys] for r in records])

    def visit(value):
        if isinstance(value,list):
            return [visit(v) for v in value]
        if not isinstance(value,dict):
            return value
        result = {}
        for key,item in value.items():
            if key=='public_reference_distances':
                records = []
                for r in item:
                    code = names.setdefault(r['name'],len(names))
                    center,extent = r['nearest_center'],r['nearest_extent']
                    if set(r)!={'name','nearest_center','nearest_extent'} or any(
                            set(ref)!=set(ref_keys) for ref in (center,extent) if ref is not None):
                        raise ValueError('Unknown field in public reference table')
                    unpack = lambda ref: [ref[k] for k in ref_keys] if ref is not None else None
                    records.append([code,unpack(center),'=' if extent==center else unpack(extent)])
                result[key] = records
            elif key in ('named_landmarks','landmarks') and isinstance(item,list) and all(isinstance(i,dict) for i in item):
                result[key] = table(item)
            else:
                result[key] = visit(item)
        return result
    packed = visit(context)
    packed['catalog_encoding'] = dict(
        names=list(names),reference_columns=ref_keys,
        instruction='Tables use rows in columns order. Each public_reference_distances row is '
                    '[name index, nearest center reference, nearest extent reference]. '
                    'Each reference follows reference_columns. An equals sign repeats the center reference.')
    return packed


class RecordedGrounder:
    """Use a recorded service result only for the same RGB, query, backend and endpoint."""
    def __init__(self, live, folder):
        self.live, self.folder = live, folder
        self.backend = live.backend

    def available(self):
        return self.live.available()

    def candidates(self, view, query, output):
        source = self.folder/output.name
        if output.exists() or not source.is_file():
            return self.live.candidates(view,query,output)
        saved = read(source)
        payload = saved.get('input', {})
        expected = dict(backend=self.backend, request_id=output.stem,
                        views=[dict(view_id=view['view_id'],role='search',image_path=view['image_path'],scale=5)],
                        concepts=[dict(concept_id='query',text=query,role='target')],max_candidates_per_view=24)
        old_views = payload.get('views', [])
        if len(old_views)!=1 or 'image_path' not in old_views[0]:
            return self.live.candidates(view,query,output)
        old_payload = dict(expected, views=[dict(expected['views'][0],image_path=old_views[0]['image_path'])])
        sha = hashlib.sha256(Path(view['image_path']).read_bytes()).hexdigest()
        def signature(data):
            fields = dict(payload=data, url=self.live.url, image_sha256=sha)
            return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()
        if (saved.get('status') != 'ok' or payload != old_payload or
                saved.get('signature') != signature(old_payload)):
            return self.live.candidates(view,query,output)
        masks = [c for c in saved['candidates'] if c.get('mask_path')]
        if not all(Path(c['mask_path']).is_file() for c in masks):
            return self.live.candidates(view,query,output)
        output.parent.mkdir(parents=True,exist_ok=True)
        for candidate in masks:
            mask = Path(candidate['mask_path'])
            destination = output.parent/mask.name
            shutil.copyfile(mask,destination)
            candidate['mask_path'] = str(destination.resolve())
        record = dict(saved, input=expected, signature=signature(expected))
        save(output,record)
        return record


def worker(task):
    ds, members, out, base, baseline_from, wait_seconds = task
    snapshot = (out/'source').resolve()
    sys.path.insert(0, str(snapshot))
    frozen = base=='strong' and ds in FROZEN
    if frozen:
        sys.path.insert(0,str(snapshot/'tests'/FROZEN[ds]))
    from navcore.history import enable_history
    from navcore.budget import PRICES
    if frozen:
        from AVDN.initialization.budget import PRICES as archive_rates
        archive_rates.update({model:PRICES[model] for model in (DECISION,REVIEW)})
    if ds == 'CityNav':
        from CityNav.navigation import Agent
        from CityNav.tools.views import Environment
        from CityNav.tools.llm import Model, AgentBudget
        from CityNav.agent.io import save_json
    else:
        from AVDN.tools.llm import Model, AgentBudget
        from AVDN.agent.io import save_json
        if ds == 'AVDN':
            if frozen:
                from AVDN.unified_history import UnifiedHistoryAgent as Agent
            else:
                from AVDN.navigation import Agent
            from AVDN.tools.views import Environment
        else:
            if frozen:
                from SatNav.history_navigation import HistoryAgent as Agent
            else:
                from SatNav.prior_navigation import PriorSearchAgent as Agent
            from SatNav.environment import Environment
    import importlib
    transport_module = importlib.import_module(Model.__module__)
    transport_module.call_model = compact_transport(transport_module.call_model)
    from AVDN.tools.sam3 import SAM3
    from AVDN.tools.dino import GroundingDINO
    from AVDN.tools.locate_anything import LocateAnything
    sam, dino = SAM3('http://127.0.0.1:8765'), GroundingDINO('http://127.0.0.1:8766')
    if not (sam.available() and dino.available()):
        raise RuntimeError('Grounding service unavailable')
    index = {}
    protocol = read(out/'protocol.json')
    reused = protocol.get('paired_from',{})
    prior_sources = read(baseline_from/'protocol.json').get('paired_from',{}) if baseline_from else {}
    if protocol.get('catalog_tables'):
        request = Model.request
        def table_request(self, context, views):
            return request(self,pack_catalog(context),views)
        Model.request = table_request
    for ident, folder in members:
        if ds+'/'+ident in reused:
            continue
        p = Path(folder)
        if p not in index:
            index[p] = {e['episode_id']:e for e in rows(p/'episodes.jsonl')}
        entry = index[p][ident]
        if ds=='SatNav':
            options = sat_options(entry,p)
            if not frozen:
                del options['history_mode']
        elif ds=='AVDN':
            options = dict(history_mode='off', normalize_review=True) if frozen else {}
        else:
            options = dict(observation_query_mode='category')
        for arm in ('baseline','keyframe'):
            directory = out/ds/arm/ident
            reference = out/ds/'baseline'/ident/'requests' if arm=='keyframe' else None
            if arm=='baseline' and baseline_from:
                source_root = Path(prior_sources.get(ds+'/'+ident,baseline_from))
                reference = source_root/ds/'baseline'/ident/'requests'
                if wait_seconds:
                    deadline = time.monotonic() + wait_seconds
                    while not (reference.parent/'result.json').is_file():
                        if time.monotonic() >= deadline:
                            raise RuntimeError('Reference episode is still incomplete: '+str(reference.parent))
                        time.sleep(5)
            while True:
                if (directory/'result.json').exists():
                    if transport_failed(directory):
                        attempts = out/'transport_attempts'/ds/arm/ident
                        attempts.mkdir(parents=True, exist_ok=True)
                        number = len(list(attempts.iterdir())) + 1
                        if number > 2:
                            raise RuntimeError('Repeated transport failures: '+str(directory))
                        previous = attempts/str(number)
                        directory.rename(previous)
                        reference = previous/'requests'
                    elif (read(directory/'result.json')['completed'] or
                          read(directory/'result.json')['termination']=='pricing_configuration_limit'):
                        break
                    else:
                        raise RuntimeError('Incomplete result needs diagnosis: '+str(directory))
                env = Environment(entry['environment'],directory/'views')
                try:
                    budget = AgentBudget(directory/'budget.json',None,save_json)
                    kwargs = dict(prefix_directory=reference,enable_thinking=False)
                    if not (ds=='AVDN' and frozen):
                        kwargs.update(decision_model=DECISION)
                    model = Model(directory/'requests',budget,REVIEW,os.environ['DASHSCOPE_API_KEY'],
                                  max_requests=72 if ds=='SatNav' else 48, **kwargs)
                    model.replay_known_errors = protocol.get('repair_shared_errors',False)
                    sam_agent,dino_agent = sam,dino
                    if reference:
                        sam_agent = RecordedGrounder(sam,reference.parent/'tools')
                        dino_agent = RecordedGrounder(dino,reference.parent/'tools')
                    agent = Agent(entry,env,model,sam_agent,directory,max_rounds=18 if ds=='SatNav' else 12,
                                  observation_grounder='dino' if ds=='AVDN' else 'sam3',
                                  grounders=dict(dino=dino_agent, locate_anything=LocateAnything(None)), **options)
                    result = enable_history(agent, 'keyframe' if arm=='keyframe' else 'off').run()
                    print(ds,arm,ident,result['termination'],flush=True)
                finally:
                    env.close()


def report(out, replacement=None):
    from shapely.geometry import Polygon
    from navcore.budget import PRICES
    protocol = read(out/'protocol.json')
    fixes = {}
    if replacement:
        audit = read(replacement/'protocol.json')
        if (not audit.get('repair_shared_errors') or Path(audit['baseline_from'])!=out.resolve()
                or any(audit[k]!=protocol[k] for k in ('base','seed','decision','review','wire_encoding'))):
            raise ValueError('The supplied pairing audit belongs to a different experiment')
        fixes = {(ds,i):replacement for ds,group in audit['episodes'].items() for i,_ in group}
    all_results = {}
    for ds, members in protocol['episodes'].items():
        truth = {r['episode_id']:r for p in set(p for _,p in members) for r in rows(Path(p)/'evaluator_only.jsonl')}
        paired = []
        for ident, folder in members:
            gt = truth[ident]
            row = {}
            for arm in ('baseline','keyframe'):
                raw_root = Path(protocol.get('paired_from',{}).get(ds+'/'+ident,out))
                root = fixes.get((ds,ident),raw_root)
                directory = root/ds/arm/ident
                if not (directory/'result.json').is_file():
                    continue
                r = read(directory/'result.json')
                if root!=raw_root and arm=='baseline':
                    raw = read(raw_root/ds/arm/ident/'result.json')
                    if any(r[k]!=raw[k] for k in ('input_sha256','termination','final','actual_stop_xy_m','model_requests')):
                        raise ValueError('The coupling audit changed the recorded baseline: '+ident)
                if ((not r['completed'] and r['termination']!='pricing_configuration_limit')
                        or transport_failed(directory)):
                    continue
                final = r['final']
                if ds=='AVDN':
                    a = Polygon(final['evaluation_polygon_xy_m']) if final else Polygon()
                    b = Polygon(gt['evaluation_polygon_xy_m'])
                    value = a.intersection(b).area/a.union(b).area
                    ok = value>.4
                elif ds=='CityNav':
                    value = math.dist(final['center_xy_m'],gt['goal_xy_m']) if final else None
                    ok = value is not None and value<=20
                else:
                    value = math.dist(r['actual_stop_xy_m'],gt['goal_xy_m'])
                    ok = r['termination']=='confirmed_final' and value<=gt['success_radius_m']
                requests = [read(f) for f in sorted((directory/'requests').glob('[0-9]*.json'))]
                roles = {(x['context']['mode'],x['model']) for x in requests}
                assert all(model==(REVIEW if mode=='review' else DECISION) for mode,model in roles)
                mem = [x for x in requests if 'keyframe_history' in x['context']]
                assert all(x['context']['mode']=='decision' for x in mem)
                cost = read(directory/'budget.json')['charged_cny']
                metered = [(x['model'],x['response']['usage']) for x in requests
                           if {'input_tokens','output_tokens'} <= set((x.get('response') or {}).get('usage') or {})]
                equivalent_cny = sum((u['input_tokens']*PRICES[m]['input'] +
                                      u['output_tokens']*PRICES[m]['output'])/1e6 for m,u in metered)
                revisions = []
                if mem:
                    revisions = [e for e in read(directory/'trace.json')['events']
                                 if e['kind'] in ('history_motion_repair','history_revision')]
                off_prefix = None
                if arm == 'keyframe':
                    divergence = directory/'requests/prefix_divergence.json'
                    if divergence.is_file():
                        index = read(divergence)['request_index']
                        if index < len(requests) and 'keyframe_history' not in requests[index]['context']:
                            off_prefix = index
                row[arm] = dict(success=ok,value=value,terminal=r['termination'],requests=len(requests),
                                input_sha256=r['input_sha256'], first_nonhistory_divergence=off_prefix,
                                actual20=(math.dist(r['actual_stop_xy_m'],gt['goal_xy_m'])<=20) if ds=='CityNav' else None,
                                charged_cny=cost,
                                usage_unavailable=len(requests)-len(metered),
                                logical_cny_with_usage=equivalent_cny,
                                geometric_repairs=sum(e['kind']=='history_motion_repair' for e in revisions),
                                history_reads=len(mem),replays=sum(bool(x.get('prefix_replayed')) for x in requests),
                                errors=sum(x.get('status')!='ok' for x in requests),
                                triggers=dict(Counter(x['context']['keyframe_history'].get('trigger','pre_decision')
                                                      for x in mem)),
                                suggestions=dict(Counter(x['context']['keyframe_history']['geometry_suggestion']['purpose']
                                    for x in mem if x['context']['keyframe_history']['geometry_suggestion'])))
            if len(row)==2:
                if row['baseline']['input_sha256'] != row['keyframe']['input_sha256']:
                    raise ValueError('Different public inputs in paired episode '+ident)
                paired.append(dict(id=ident,**row))
        summary = {k:sum(r[k]['success'] for r in paired) for k in ('baseline','keyframe')}
        summary.update(paired=len(paired),planned=len(members),
                       gained=sum(r['keyframe']['success'] and not r['baseline']['success'] for r in paired),
                       lost=sum(r['baseline']['success'] and not r['keyframe']['success'] for r in paired),
                       activated=sum(bool(r['keyframe']['history_reads']) for r in paired))
        if ds=='CityNav':
            summary.update(actual20={k:sum(r[k]['actual20'] for r in paired) for k in ('baseline','keyframe')})
            summary['actual20_gained'] = sum(r['keyframe']['actual20'] and not r['baseline']['actual20'] for r in paired)
            summary['actual20_lost'] = sum(r['baseline']['actual20'] and not r['keyframe']['actual20'] for r in paired)
        if ds=='AVDN':
            summary['iou_gt03'] = {k:sum(r[k]['value']>.3 for r in paired) for k in ('baseline','keyframe')}
            summary['iou_gt03_gained'] = sum(r['keyframe']['value']>.3 and r['baseline']['value']<=.3 for r in paired)
            summary['iou_gt03_lost'] = sum(r['baseline']['value']>.3 and r['keyframe']['value']<=.3 for r in paired)
        for key in ('requests','errors','replays','history_reads','charged_cny','logical_cny_with_usage',
                    'usage_unavailable','geometric_repairs'):
            summary[key] = {arm:round(sum(r[arm][key] for r in paired),6) for arm in ('baseline','keyframe')}
        summary['pricing_refusals'] = {arm:sum(r[arm]['terminal']=='pricing_configuration_limit' for r in paired)
                                       for arm in ('baseline','keyframe')}
        summary['diverged_before_history'] = sum(r['keyframe']['first_nonhistory_divergence'] is not None
                                                 for r in paired)
        if replacement and (summary['diverged_before_history'] or len(paired)!=len(members)):
            raise ValueError('Incomplete matched evaluation: '+ds)
        all_results[ds] = dict(summary=summary,episodes=paired)
        print(ds,summary,flush=True)
    save(out/('matched_results.json' if replacement else 'results.json'),all_results)


def frozen_worker(task):
    import runpy
    runner = task[2]/'source/experiments/keyframe_history.py'
    runpy.run_path(str(runner))['worker'](task)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','resume','report'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--base',choices=('strong','current'),default='strong')
    parser.add_argument('--baseline-from',type=Path)
    parser.add_argument('--cross-base-prefix',action='store_true',
                        help='Allow a different baseline backbone; each input still requires exact replay matching')
    parser.add_argument('--repair-shared-errors',action='store_true')
    parser.add_argument('--replace-pairs-from',type=Path)
    parser.add_argument('--paired-from',type=Path,nargs='+',default=[])
    parser.add_argument('--min-catalog',type=int,default=0)
    parser.add_argument('--catalog-tables',action='store_true')
    parser.add_argument('--wait-for-baseline',type=int,default=0,metavar='SECONDS')
    parser.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    parser.add_argument('--count',type=int,default=8)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--lanes',type=int,default=2)
    parser.add_argument('--seed',default='2dnav-keyframes-20261126')
    args=parser.parse_args()
    if args.command in ('run','resume'):
        if args.lanes < 1:
            parser.error('--lanes must be positive')
        if args.command == 'resume':
            protocol = read(args.out/'protocol.json')
            args.baseline_from = Path(protocol['baseline_from']) if 'baseline_from' in protocol else None
        else:
            protocol=prepare(args.out,args.seed,args.start,args.count,args.datasets,args.base,args.baseline_from,
                             args.paired_from,args.min_catalog,args.catalog_tables,args.cross_base_prefix,
                             args.repair_shared_errors)
        tasks=[(ds,members[i::args.lanes],args.out.resolve(),protocol['base'],args.baseline_from,args.wait_for_baseline) for ds,members in protocol['episodes'].items() if ds in args.datasets
               for i in range(min(args.lanes,len(members)))]
        # Each process gets one dataset import graph, including its frozen dependencies.
        processes=[Process(target=frozen_worker,args=(task,)) for task in tasks]
        for proc in processes:
            proc.start()
        for proc in processes:
            proc.join()
        if any(proc.exitcode for proc in processes):
            raise SystemExit('One or more workers stopped; see their first error.')
    report(args.out,args.replace_pairs_from)
