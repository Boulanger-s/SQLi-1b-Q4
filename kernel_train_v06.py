import os,glob,zipfile,subprocess,sys,shutil
os.environ.update({"VARIANT":"v06","EPOCHS":"2","LR":"7e-5","LORA_R":"16","OUT_DIR":"/kaggle/working/sqli-1b-v06"})
zips=glob.glob("/kaggle/input/**/dataset-v1.zip",recursive=True)
print("zips",zips)
zipfile.ZipFile(zips[0]).extractall("/kaggle/working/pkg")
os.environ["DATA_DIR"]="/kaggle/working/pkg/dataset-v1"
subprocess.check_call([sys.executable,"/kaggle/working/pkg/train_v1.py"])
shutil.make_archive("/kaggle/working/sqli-1b-v06","zip","/kaggle/working","sqli-1b-v06")
print("KERNEL_DONE")
