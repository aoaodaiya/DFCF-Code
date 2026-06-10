# Improving the Effective Coverage Space for Source-Free Domain Generalization

## Datasets

- PACS: https://drive.google.com/uc?id=1m4X4fROCCXMO0lRLrr6Zz9Vb3974NWhE
- VLCS: http://www.mediafire.com/file/7yv132lgn1v267r/vlcs.tar.gz/file
- OfficeHome:  https://drive.google.com/file/d/0B81rNlvomiwed0V1YUxQdC1uOTg/view?resourcekey=0-2SNWq0CDAuWOBRRBL7ZZsw
- DomainNet:  http://ai.bu.edu/DomainNet/

**You can also run script and wait for auto download.**

## Uasge

**Init:**
```shell
conda env create -f environment.yml
conda activate DFCF
```

**Train and test:**
```shell
cd scripts
sh train_{pacs/vlcs/office/domain}.sh
```
