<?php
$host='120.96.72.161';
$user='a2';
$passwd='12345678';
$database='test01';

$conn=mysqli_connect($host, $user, $passwd);
if (empty($conn))
{
   print mysqli_error($conn);
   die("無法連結資料庫管理系統!");
   exit;
}
else
{
   echo "連結DBMS成功~";
   echo "<br>";
}

if (!mysqli_select_db($conn, $database))
{
   die("無法連結資料庫!");
}
else
{
   echo "連結".$database."資料庫成功~";
   echo "<br>";
}

mysqli_query($conn, "SET NAMES 'UTF-8'");


$age1=$_GET["v1"];
$sql1="INSERT INTO a01 (name, age, salary) VALUES ('John', $age1, 66666.66)";
$result=mysqli_query($conn, $sql1);
echo "插入資料完畢!";echo "<br>";
?>




