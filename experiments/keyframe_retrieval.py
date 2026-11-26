"""Chronological retrieval ablation on archived trajectories, with offline endpoint scoring."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from shapely.geometry import Point
from shapely.ops import unary_union

from keyframe_history import ARCHIVES, ROOT, read, rows, save
from navcore.history import angle_delta, frame_graph, retrieve, words


def policy_selection(entry, trace):
    views = {v['view_id']:v for v in trace['views']}
    def parent(view):
        while view.get('parent_id'):
            view = views[view['parent_id']]
        return view
    agent = SimpleNamespace(events=[],memory=dict(visits=[],confirmed_auxiliary=[]),allowed=set(),
                            main_parent=parent, env=SimpleNamespace(spec=entry['environment'],views=views))
    previous = None
    last_main = None
    looked = set()
    target = entry['initialization']['final_target']
    turns = entry['agent_input']['turns']
    query = ' '.join(filter(None,(target,turns[-1]['text'] if turns else '')))
    for event in trace['events']:
        if event['kind']=='move' and event['source']=='reviewed_auxiliary' and previous is not None:
            agent.memory['confirmed_auxiliary'].append(previous)
        if event['kind']=='review_result' and event['answer']['verdict']=='confirm':
            previous=event.get('refined')
        if event['kind']=='model_response' and event['status']=='ok' and event['view_ids']:
            ident = event['view_ids'][0]
            main = views.get(ident,{})
            delivered = [views.get(i,{}) for i in event['view_ids']]
            is_review = any(v.get('source')=='mandatory_review' for v in delivered)
            if not is_review and main.get('source')=='main' and last_main!=ident:
                corners = main['world_corners_xy_m']
                pos = [sum(v[i] for v in corners)/4 for i in range(2)]
                agent.memory['visits'].append(dict(view_id=ident,xy_m=pos,heading_deg=main['image_up_heading_deg']))
                last_main=ident
            # First decision offering a genuine selection among >=3 historical
            # cameras. No termination status or outcome participates in this choice.
            ids=set(v['view_id'] for v in agent.memory['visits'])
            if len(ids)>=4 and main.get('source')=='main' and not is_review and ident not in looked:
                looked.add(ident)
                frames=frame_graph(agent,main)
                recent={}
                for f in frames[:-1]:
                    if f.pose != frames[-1].pose:
                        recent.pop(f.pose,None)
                        recent[f.pose] = f
                if len(recent)>=3:
                    rank=list(recent.values())
                    semantic=sorted(rank,key=lambda f:(len(words(query)&f.terms),f.index),reverse=True)
                    coverage=frames[-1].area
                    spatial=[]
                    available=list(rank)
                    for _ in range(2):
                        best=max(range(len(available)),key=lambda i:
                                 (available[i].area.difference(coverage).area,available[i].index))
                        row=available.pop(best)
                        spatial.append(row)
                        coverage=coverage.union(row.area)
                    return frames[-1],rank,{
                        'most_recent':rank[-2:], 'semantic':semantic[:2], 'coverage_only':spatial,
                        'without_local_continuity':retrieve(frames,query,local_continuity=False),
                        'keyframe':retrieve(frames,query)}
            agent.allowed.update(event['view_ids'])
        agent.events.append(event)
    return None


def data(ds):
    if ds=='CityNav':
        idx=read(ROOT/'out/23_citynav500_decision35/20261103/merged_final_localization_evaluation.json')
        groups={}
        for r in idx['episodes']:
            groups.setdefault(Path(r['result_path']).parents[2],set()).add(r['episode_id'])
    else:
        groups={p:None for p in ROOT.glob(ARCHIVES[ds])}
    for root,ids in groups.items():
        # Join labels only after retrieval.
        gt={r['episode_id']:r for r in rows(root/'evaluator_only.jsonl')}
        for e in rows(root/'episodes.jsonl'):
            ident=e['episode_id']
            if ids is not None and ident not in ids:
                continue
            yield e,root/'episodes'/ident/'trace.json',gt[ident]


def main(out):
    totals={}
    for ds in ARCHIVES:
        counts=Counter()
        aggregation={name:Counter() for name in ('most_recent','semantic','coverage_only','without_local_continuity','keyframe')}
        for e,trace,gt in data(ds):
            counts['episodes']+=1
            choice=policy_selection(e,read(trace))
            if choice is None:
                continue
            current,history,methods=choice
            counts['eligible']+=1
            point=Point(gt['goal_xy_m'])
            used=not current.area.covers(point) and any(f.area.covers(point) for f in history)
            counts['endpoint_only_in_history']+=used
            for name,frames in methods.items():
                assert len(frames)==2 and len({f.view['view_id'] for f in frames})==2
                a=aggregation[name]
                a['endpoint_recalled']+=bool(used and any(f.area.covers(point) for f in frames))
                a['outside_current_footprints']+=unary_union([f.area for f in frames]).difference(current.area).area/current.area.area
                left,right=sorted(frames,key=lambda f:f.index)
                a['ordered_turn_pairs']+=int(right.index==left.index+1 and abs(angle_delta(left.heading,right.heading))>=25)
        totals[ds]=dict(counts=counts,methods=aggregation)
        print(ds,counts,dict(aggregation),flush=True)
    save(out,totals)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
