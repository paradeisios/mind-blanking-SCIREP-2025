NJOBS=16

subjects=`python list_subjects.py`
sessions=`python list_sessions.py`
reductions=`python list_reductions.py`

n_subjects=`echo $subjects | wc -w`
n_sessions=`echo $sessions | wc -w`
n_reductions=`echo $reductions | wc -w`

echo "This will queue ${n_subjects} subjects with ${n_sessions} sessions and ${n_reductions} each."
echo "Are you sure? Press y or Y to continue."
read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog physio_job.log --resume --resume-failed --tag --delay 1 python compute_physio_markers.py --report True --subject={1}  --session={2} --reduce={3} ::: $subjects ::: $sessions ::: $reductions

fi
