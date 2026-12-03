import os
os.environ['OPENBLAS_NUM_THREADS']='2'; os.environ['OMP_NUM_THREADS']='2'; os.environ['MKL_NUM_THREADS']='2'
import sys,zipfile,io,json
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageOps
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score,accuracy_score,classification_report
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_sample_weight
seed=42
out=Path(__file__).resolve().parent
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else 'blue-cart-check.zip')
train=pd.read_csv(z.open('train.csv')); test=pd.read_csv(z.open('test.csv')); sample=pd.read_csv(z.open('sample_submission.csv'))
labels=sorted(train.label.unique()); print(train.groupby(['split','label']).size(),flush=True)
def features(path):
 im=Image.open(io.BytesIO(z.read(path))).convert('RGB'); im=ImageOps.pad(im,(96,96),color=(127,127,127)); a=np.asarray(im)/255.
 h=hog(a,orientations=9,pixels_per_cell=(12,12),cells_per_block=(2,2),channel_axis=-1)
 hist=np.concatenate([np.histogram(a[:,:,c],bins=16,range=(0,1),density=True)[0]/16 for c in range(3)])
 small=np.asarray(im.resize((12,12))).ravel()/255.
 return np.concatenate([h,hist,small])
X=np.stack([features(p) for p in train.image]); y=train.label.to_numpy(); T=np.stack([features(p) for p in test.image]); tr=train.split.eq('train').to_numpy(); va=~tr
results={}; models={'dummy':lambda:DummyClassifier(strategy='most_frequent'), 'run1':lambda:make_pipeline(StandardScaler(),LogisticRegression(C=0.1,class_weight='balanced',max_iter=1000,random_state=seed)), 'run2':lambda:make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(64,),alpha=0.1,max_iter=100,random_state=seed,early_stopping=False,learning_rate_init=.001))}
for name,make in models.items():
 m=make(); m.fit(X[tr],y[tr]); p=m.predict(X[va]); results[name]={'dev_macro_f1':f1_score(y[va],p,labels=labels,average='macro',zero_division=0),'dev_accuracy':accuracy_score(y[va],p),'report':classification_report(y[va],p,labels=labels,output_dict=True,zero_division=0)}; print(name,results[name]['dev_macro_f1'],flush=True)
 m=make(); m.fit(X,y); pred=m.predict(T); submission=sample[['id']].merge(pd.DataFrame({'id':test.id,'label':pred}),on='id',validate='one_to_one'); assert len(submission)==len(test) and submission.label.notna().all(); submission.to_csv(out/f'{name}_submission.csv',index=False)
(out/'metrics.json').write_text(json.dumps(results,indent=2)); print('Finished',flush=True)
