NJOBS=16

subjects=`python list_subjects.py`
sessions=`python list_sessions.py`

n_subjects=`echo $subjects | wc -w`
n_sessions=`echo $sessions | wc -w`

echo "This will queue ${n_subjects} subjects with ${n_sessions} sessions each."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog bids_job.log --resume --resume-failed --tag --delay 0 python raw_to_bids.py --subject={1}  --session={2} ::: $subjects ::: $sessions
fi
