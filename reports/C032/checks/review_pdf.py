"""Render the local C032 review handout from the saved vector charts."""
from pathlib import Path
import json
import matplotlib.font_manager as fm
import pymupdf as pdf

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'C032_experiment_review.pdf'
fontpath = [fm.findfont(fm.FontProperties(family='DejaVu Sans',weight=w)) for w in ('normal','bold')]
fonts = [pdf.Font(fontfile=f) for f in fontpath]
doc = pdf.open()
toc=[]
ink=(.105,.105,.15)
grey=(.28,.29,.36)
accent=(.61,.075,.206)
bar=(.86,.86,.89)
navy=(.145,.115,.36)


def text(x,y,s,size=10,b=False,color=ink,right=False):
    width=fonts[int(b)].text_length(s,fontsize=size)
    if right:
        x-=width
    if x<16 or x+width>563:
        raise ValueError((x,y,width,s))
    page.insert_text((x,y),s,fontname='F'+str(int(b)),fontsize=size,color=color)


def start(label,title,dek):
    global page
    page=doc.new_page(width=595,height=842)
    for i,p in enumerate(fontpath):
        page.insert_font(fontname='F'+str(i),fontfile=p)
    toc.append([1,title,len(doc)])
    text(42,38,'MOE MODELS FROM SCRATCH     /     C032',9,True,navy)
    text(553,38,label.upper(),9,True,accent,True)
    page.draw_line((42,51),(553,51),color=navy,width=.85)
    text(42,89,title,20,True)
    para(116,dek,11,grey)
    page.draw_line((42,794),(553,794),color=bar,width=.7)
    text(42,814,'LOCAL REVIEW     /     EXPERIMENTS AND CONTROLS',8,True,grey)
    text(553,814,f'{len(doc):02}   /   07',8.5,True,navy,True)


def para(y,s,size=10.5,color=ink):
    line=''
    for word in s.split():
        proposal=(line+' '+word).strip()
        if fonts[0].text_length(proposal,size)>509:
            text(42,y,line,size,color=color)
            line=word
            y+=size*1.48
        else:
            line=proposal
    text(42,y,line,size,color=color)
    return y


def sub(y,s):
    text(42,y,s,12.5,True,navy)


def table(y,headers,cols,rows):
    for j,r in enumerate([headers]+rows):
        y0=y+24*j
        if j==0 or j%2==0:
            page.draw_rect((42,y0-15,553,y0+9),color=None,fill=navy if j==0 else (.963,.963,.978))
        for i,(x,s) in enumerate(zip(cols,r,strict=True)):
            text(x,y0+1,s,9.1,j==0,(1,1,1) if not j else ink,i>0)
    page.draw_line((42,y0+9),(553,y0+9),color=bar,width=.7)


def chart(path,y,h,i=0,clip=None):
    with pdf.open(ROOT/path) as src:
        page.show_pdf_page(pdf.Rect(42,y,553,y+h),src,i,clip=pdf.Rect(*clip) if clip else None)


start("A   /   Rotating the holdout","More requests fit. Loss still varies.",
      "Across four sentence splits, feedback reduced rejection for all twelve initializations. Prediction loss fell for eight and rose for four.")
chart('A/rotations.pdf',146,266)
para(439,"Each circle is Bias minus Shared for one seed, averaged over four rotations of the missing name–verb–noun combinations. The vertical line marks zero. Diamonds show the mean, with bars spanning the central 95% of 10,000 resampled seed means.",9.7,grey)
table(514,['Measure','Shared','Bias','Change','95% interval'],[51,233,309,386,545],[
 ['Rejected requests','21.67%','12.15%','−9.52 pp','−11.33 to −7.68 pp'],
 ['Nats per target','1.29198','1.29008','−0.00190','−0.00801 to +0.00579']])
sub(607,"What the interval covers")
para(632,"For each of 12 seeds, train five models on each of four folds. Keep the last of 48 updates and compare the same validation sentences at quota six. Training rows overlap across folds, so the uncertainty calculation resamples seeds. It does not measure variation across new grammars.")
para(723,"The 240 fits used 552,960 training targets. Replaying the last weights at four sparse quotas and one dense setting produced 816 terminal comparisons. The original 20 overlapping checkpoints agreed to better than 10⁻¹⁰.",9.8,grey)

start("A   /   A count reference","How much does the format reveal?",
      "A predictor using the current position and just two recent characters scored 0.2515 nats per target. The template supplies much of the answer.")
table(169,['Training-only predictor','Nats per target','Information used'],[51,330,544],[
 ['Position','0.8141','Index in the template'],
 ['One input','0.3055','Index and last character'],
 ['Two inputs','0.2515','Index and last two characters'],
 ['Dense decoder','1.2748','Entire available prefix'],
 ['Bias decoder','1.2901','Entire available prefix']])
para(331,"The counts add 0.01 per symbol. All four folds give the same three count scores. Short training on fixed-format sentences makes these useful controls. The ranking says little about performance on unconstrained text.")
sub(414,"Two questions at the noun initial")
chart('A/nouns.pdf',435,212)
para(667,"Each curve includes 768 observations per model. The first cost is −log p(S), where S contains the four legal initials. The second is −log p(y | S). Adding those two costs gives the target loss for each sentence.",9.9,grey)
para(732,"Bias spends 1.013 nats reaching the set and 1.450 choosing within it. A uniform choice within the set costs 1.386. The model still struggles with the withheld noun.")

start("B   /   Distant cue","Can the decoder copy the first letter?",
      "Put eleven filler letters between a cue and its copy. Score only that last prediction. Every filler appears with all four cues, and no filler crosses splits.")
chart('B/accuracy.pdf',156,206)
table(413,['Model','Test NLL','Accuracy','Rotated cue','Final drops'],[51,236,320,426,544],[
 ['Dense','0.002839','100%','0%','—'],
 ['Shared','0.002821','100%','0%','2,247 / 2,560'],
 ['Bias','0.002823','100%','0%','2,167 / 2,560'],
 ['Masked Shared','1.397426','25%','25%','2,560 / 2,560']])
para(555,"Accuracy scores all 29 symbols. Restricting the prediction to the four cues gives the same results. Rotating the cue leaves the target fixed. The visible models always follow the new cue. The masked model always receives m.",9.9,grey)
sub(635,"The task reaches its ceiling")
para(661,"With five seeds and the final checkpoint at step 512, Shared beats masked Shared by exactly 75 percentage points in every pair. A copy lookup is perfect by construction. The experiment checks whether the distant input reaches the output. It cannot decide which model would learn natural text better.")
para(756,"The split contains 512 training, 64 validation and 64 test fillers, each with four labels.",9.5,grey)

start("C   /   Function swaps","What changes if two experts trade jobs?",
      "Swap the functions after selection. Keep inputs, residuals, the shared path, ordered IDs, gates and admissions fixed. Compare the same targets.")
chart('C/swaps.pdf',149,382)
sub(562,"The difference survives full admission")
para(589,"For Bias, averaging the six swaps raises loss by 0.01857 nats at quota six. The seed bootstrap interval is +0.01470 to +0.02284. With capacity for every request the change is +0.01978. Shared also increases, by +0.01814 and +0.01720 respectively.")
para(671,"Identity, joint relabeling with tie priorities preserved, and identical copies all leave logits unchanged to within 2.7 × 10⁻¹⁵. An independent decoder replay checked all 1,152 swaps. The fitted functions matter, but no particular expert number has an established linguistic meaning.")
para(762,"A row or column denotes a parameter slot within a fit. Slot numbers need not align across fits.",9.4,grey)

start("D   /   One CPU thread","Less arithmetic did not ensure less time",
      "The primary comparison used Shared, seed 17, four sequences of twelve inputs and quota six. Of 96 requested rows, 79 were admitted.")
table(168,['Method','Rows computed','Issued MACs','Inference, µs','Train pass, µs'],[51,248,341,443,545],[
 ['Padded','96','150,528','206.292','533.791'],
 ['Grouped','79','137,472','203.917','493.167'],
 ['All then mask','192','224,256','180.000','429.166'],
 ['Dense','—','147,456','19.541','77.917']])
para(311,"Times are medians of launch medians. Training here includes forward and backward passes, without an optimizer update. The ratio below pairs measurements within each timed block before taking medians.",9.8,grey)
chart('D/timing.pdf',362,298,2,(5,126,751,642))
para(689,"The median paired ratio of grouped to padded inference was 0.9882. Evaluating all experts and then masking beat padding in 35 of 36 inference cells. No sparse median beat Dense at the same batch size. These results apply to these small CPU implementations. They do not estimate network or accelerator performance.")

start("Chapter 12   /   Inference","A correct cache can give a wrong answer",
      "Both decoding paths produced the same characters. Only six of 80 completions matched the held-out sentence. Nineteen matched a training sentence and 55 fell outside the grammar.")
sub(179,"One example, without correcting the output")
para(206,"Given “ada sees ” at seed 17, the model completed “ada sees dog.” The held-out text was “ada sees fox.” Equality of two implementations is a different test from correctness of the prediction.")
chart('inference/calls.pdf',268,201)
para(497,"Seed 17, 16 prompts, four predictions, experts 0 and 1 on the first device. The frontier counts only the final input before each choice. A full cached call includes the other eight prompt positions per sequence.",9.9,grey)
table(579,['Scope','Positions','Requests','Accepted','Remote trips'],[51,236,329,431,543],[
 ['Frontier','64','128','103','48'],
 ['Cache, full call','192','384','359','181'],
 ['Replay, full call','672','1,344','1,300','665']])
para(703,"Combining remote work for the same row and destination reduces 181 round trips to 138 in the full cached call. At 64 bytes per round trip the simulated vector payload falls from 11,584 to 8,832 bytes. This excludes protocol overhead and waiting.")

start("Chapters 2–9   /   Controls","Which comparison changes the answer?",
      "The original dense checkpoint and historical measurements stay fixed. Five companion experiments make the evaluation unit and the controls explicit.")
sub(169,"Chapter 2    /    Check what the model actually saw")
para(195,"The training pool contains 411 of 643 complete validation windows. At the level of a visible prefix and its target, 9,883 of 10,288 pairs recur. Reconstructing the sampler gives 9,732. The original training run did not retain its batch indices.")
sub(279,"Chapter 4    /    Keep the same 2,011 refusals")
para(305,"With unit weights the cap adds 0.038491 nats per target. Retaining the original gates gives 0.035847. Recording only which requests were refused loses part of the explanation.")
sub(379,"Chapter 7    /    Test the fourth objective")
para(405,"At update 20, adding the partition penalty raises loss by 0.001359 without balance and lowers it by 0.000664 with balance. Each change removes one rejection.")
sub(471,"Chapter 8    /    Group identical functions")
para(496,"Category-weighted total variation is 0.171 by ID and zero by function family. Expanding the function exchange from eight windows to all 643 reduces the loss contrast from 0.002106 to 0.000625 nats.")
chart('early/data/ch09/ch09-feedback-history.pdf',550,165)
para(741,"Chapter 9    /    Rates 0.005 and 0.01 reverse their rejection ranking between states 19 and 20. The last point alone conceals this sensitivity.",9.9,grey)

doc.set_toc(toc)
doc.set_metadata(dict(title='MoE Models from Scratch | C032 experiments and controls',
                      subject='Experimental results for local review'))
doc.subset_fonts()
doc.save(REPORT,garbage=4,deflate=True)
