# %%
from lib.constants import SRC

# %%

subjects = [item.name for item in SRC.glob("sub*") if item.is_dir()]

for subject in subjects:
    print(subject)


# %%
