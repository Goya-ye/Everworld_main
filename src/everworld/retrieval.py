"""Persistent FTS index of captioned evidence; visual selection remains the brain's job."""
import re,sqlite3
from pathlib import Path

def terms(text):
    ascii_terms=re.findall(r'[a-zA-Z0-9_]+',text.lower())
    chinese=re.findall(r'[\u4e00-\u9fff]+',text)
    for run in chinese:
        ascii_terms.extend(run[i:i+2] for i in range(max(1,len(run)-1)))
    return ascii_terms

class FrameIndex:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS frames USING fts5(id UNINDEXED,scene UNINDEXED,caption)')
    def sync(self,world):
        self.db.execute('DELETE FROM frames')
        extra={}
        for t in world.transitions.values():
            for fid in t.frame_ids:extra[fid]=extra.get(fid,'')+' '+t.description
        for obj in world.objects.values():extra[obj.last_visible_frame_id]=extra.get(obj.last_visible_frame_id,'')+' '+obj.description
        values=[]
        for f in world.frames.values():
            scene=world.scenes.get(f.scene_id)
            text=' '.join([f.reason,str(f.view_id),scene.description if scene else '',extra.get(f.id,'')])
            values.append((f.id,f.scene_id or '', ' '.join(terms(text))))
        self.db.executemany('INSERT INTO frames VALUES (?,?,?)',values);self.db.commit()
    def search(self,query,scene_id=None,limit=24):
        tokens=terms(query)
        if not tokens:return []
        match=' OR '.join('"'+x.replace('"','""')+'"' for x in tokens)
        sql='SELECT id FROM frames WHERE frames MATCH ?';args=[match]
        if scene_id:sql+=' AND scene=?';args.append(scene_id)
        sql+=' ORDER BY bm25(frames) LIMIT ?';args.append(limit)
        return [row[0] for row in self.db.execute(sql,args)]
    def close(self):self.db.close()
